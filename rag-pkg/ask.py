#!/usr/bin/env python3
"""Retrieve from the offline RAG index (sqlite-vec + FTS5) and answer via Ollama."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import sqlite_vec
from fastembed import TextEmbedding

PKG_DIR = Path(__file__).resolve().parent
DB_PATH = PKG_DIR / "index" / "survive.sqlite"
DEFAULT_CACHE_DIR = Path(os.environ.get("FASTEMBED_CACHE_PATH", PKG_DIR / "models"))
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_OLLAMA_MODELS_DIR = Path(os.environ.get("OLLAMA_MODELS", "/ssd/models"))
DEFAULT_K = 5
DEFAULT_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "4096"))
DEFAULT_LOW_TRUST_PENALTY = 0.05
DEFAULT_MAX_LOW_TRUST_PER_SOURCE = 2
DEFAULT_FTS_BONUS = 0.04
DEFAULT_MAX_DISTANCE = 0.86

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "get", "have", "how", "i", "if", "in", "is", "it",
        "make", "me", "my", "of", "on", "or", "should", "that", "the", "to",
        "use", "was", "what", "when", "where", "which", "who", "why", "with",
        "you", "your",
    }
)


def open_db(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise SystemExit(
            f"Missing index at {path}. Run: uv run python build-database.py"
        )
    db = sqlite3.connect(path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.row_factory = sqlite3.Row
    return db


def index_meta(db: sqlite3.Connection) -> dict[str, str]:
    rows = db.execute("SELECT key, value FROM index_meta").fetchall()
    return {r["key"]: r["value"] for r in rows}


def load_embedder(
    model_name: str,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    allow_download: bool = False,
) -> TextEmbedding:
    """Load the local ONNX embedder offline-first."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        return TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir),
            local_files_only=True,
        )
    except Exception:
        if not allow_download:
            raise SystemExit(
                f"Embedding model {model_name!r} not found in offline cache ({cache_dir}).\n"
                "Run `uv run python build-database.py` once while online (or pass --allow-download)."
            )
        return TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir),
            local_files_only=False,
        )


def build_fts_query(question: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]{2,}", question.lower())
    terms = [t for t in tokens if t not in _STOPWORDS]
    if not terms:
        terms = tokens
    unique_terms = list(dict.fromkeys(terms))[:10]
    return " OR ".join(f'"{t}"' for t in unique_terms)


def rank_hits(
    rows: list[dict[str, Any]],
    *,
    k: int,
    prefer_high_trust: bool = True,
    low_trust_penalty: float = DEFAULT_LOW_TRUST_PENALTY,
    max_low_trust_per_source: int = DEFAULT_MAX_LOW_TRUST_PER_SOURCE,
    fts_bonus: float = DEFAULT_FTS_BONUS,
    fts_hit_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Rank vector hits with bounded trust-tier preference and per-source diversity cap.

    High-trust chunks win close matches via a bounded penalty on low-trust chunks
    rather than a hard sort, so genuinely relevant low-trust topics (e.g.
    blacksmithing, gardening) are not buried by unrelated high-trust passages.
    Oversized low-trust books are capped at ``max_low_trust_per_source`` hits.
    """
    fts_ids = fts_hit_ids or set()
    scored: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        eff = float(item["distance"])
        if prefer_high_trust and item.get("trust_tier") != "high":
            eff += low_trust_penalty
        if item.get("chunk_id") in fts_ids:
            eff -= fts_bonus
            item["fts_match"] = True
        else:
            item["fts_match"] = False
        item["effective_distance"] = eff
        scored.append(item)

    scored.sort(key=lambda r: (r["effective_distance"], r["distance"]))

    selected: list[dict[str, Any]] = []
    low_source_counts: Counter[str] = Counter()
    overflow: list[dict[str, Any]] = []

    for item in scored:
        source_id = str(item.get("source_id") or "")
        is_low = item.get("trust_tier") != "high"
        if is_low and max_low_trust_per_source > 0 and low_source_counts[source_id] >= max_low_trust_per_source:
            overflow.append(item)
            continue
        selected.append(item)
        if is_low:
            low_source_counts[source_id] += 1
        if len(selected) >= k:
            break

    if len(selected) < k:
        selected.extend(overflow[: k - len(selected)])

    return selected


def retrieve(
    db: sqlite3.Connection,
    model: TextEmbedding,
    question: str,
    *,
    k: int = DEFAULT_K,
    prefer_high_trust: bool = True,
    low_trust_penalty: float = DEFAULT_LOW_TRUST_PENALTY,
    max_low_trust_per_source: int = DEFAULT_MAX_LOW_TRUST_PER_SOURCE,
    use_fts: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    t0 = time.perf_counter()
    query_vec = next(model.query_embed(question))
    t_embed = time.perf_counter() - t0

    t1 = time.perf_counter()
    fetch_k = max(k * 6, 25)
    hits = db.execute(
        """
        SELECT
          c.chunk_id,
          c.text,
          c.source_title,
          c.source_id,
          c.trust_tier,
          c.url,
          c.page,
          c.edibility_claim_review,
          v.distance
        FROM chunk_vec AS v
        JOIN chunks AS c ON c.rowid = v.rowid
        WHERE v.embedding MATCH ?
          AND k = ?
        ORDER BY v.distance
        """,
        (sqlite_vec.serialize_float32(query_vec.tolist()), fetch_k),
    ).fetchall()
    rows = [dict(h) for h in hits]

    fts_hit_ids: set[str] = set()
    if use_fts:
        fts_query = build_fts_query(question)
        if fts_query:
            try:
                fts_rows = db.execute(
                    """
                    SELECT c.chunk_id
                    FROM chunks_fts AS f
                    JOIN chunks AS c ON c.rowid = f.rowid
                    WHERE chunks_fts MATCH ?
                    ORDER BY bm25(chunks_fts)
                    LIMIT ?
                    """,
                    (fts_query, fetch_k),
                ).fetchall()
                fts_hit_ids = {r["chunk_id"] for r in fts_rows}
            except sqlite3.OperationalError:
                fts_hit_ids = set()

    ranked = rank_hits(
        rows,
        k=k,
        prefer_high_trust=prefer_high_trust,
        low_trust_penalty=low_trust_penalty,
        max_low_trust_per_source=max_low_trust_per_source,
        fts_hit_ids=fts_hit_ids,
    )
    t_search = time.perf_counter() - t1
    return ranked, {"embed_s": t_embed, "search_s": t_search}


def build_prompt(question: str, hits: list[dict[str, Any]]) -> tuple[str, str]:
    blocks: list[str] = []
    for i, h in enumerate(hits, start=1):
        cite = f"[{i}] {h['source_title']}"
        if h["page"] is not None:
            cite += f", p.{h['page']}"
        cite += f" ({h['url']})"
        notes: list[str] = []
        if h["trust_tier"] == "low":
            notes.append("LOW TRUST")
        if h.get("edibility_claim_review"):
            notes.append("NOT edibility authority — historical claim only")
        note = f" [{'; '.join(notes)}]" if notes else ""
        blocks.append(f"{cite}{note}\n{h['text']}")

    context = "\n\n---\n\n".join(blocks)
    system = (
        "You are Pocket Crockett, an offline survival assistant. "
        "Answer ONLY with facts explicitly stated in the provided SOURCES — do NOT add "
        "outside facts, chemical names, dosages, or symptoms from memory. "
        "Cite every factual claim inline as [1], [2], etc. "
        "If the sources do not specifically answer part or all of the question, say so plainly. "
        "Prefer high-trust sources. Never treat low-trust or "
        "needs_human_review material as edibility or medical authority. "
        "Never advise eating a wild mushroom or unverified wild plant. "
        "Be calm, practical, and concise."
    )
    user = f"SOURCES:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
    return system, user


def evict_ollama_blob_page_cache(models_dir: Path = DEFAULT_OLLAMA_MODELS_DIR) -> int:
    """Advise the kernel to drop page cache for Ollama model blobs.

    On Jetson Orin Nano (Tegra UMA / nvmap), Linux buff/cache from recently pulled
    or read GGUF files is not always reclaimed by cudaMalloc, causing HTTP 500
    'unable to allocate CUDA0 buffer' errors despite gigabytes of available RAM.
    POSIX_FADV_DONTNEED releases clean cached pages without requiring root.
    """
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return 0
    blobs_dir = models_dir / "blobs"
    if not blobs_dir.is_dir():
        return 0
    evicted = 0
    for path in blobs_dir.iterdir():
        if not path.is_file():
            continue
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                evicted += 1
            finally:
                os.close(fd)
        except OSError:
            continue
    return evicted


def ollama_chat(
    *,
    base_url: str,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.2,
    num_ctx: int = DEFAULT_NUM_CTX,
    use_mmap: bool = False,
    stream: bool = True,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model,
        "stream": stream,
        "options": {"temperature": temperature, "num_ctx": num_ctx, "use_mmap": use_mmap},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    data = json.dumps(payload).encode("utf-8")

    for attempt in range(2):
        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                if not stream:
                    body = json.loads(resp.read().decode("utf-8"))
                    message = body.get("message") or {}
                    content = (message.get("content") or "").strip()
                    if not content:
                        raise SystemExit(f"Unexpected Ollama response: {body!r}")
                    return content, _extract_ollama_stats(body, time.perf_counter() - t0)

                chunks: list[str] = []
                final_meta: dict[str, Any] = {}
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    token = (event.get("message") or {}).get("content") or ""
                    if token:
                        sys.stdout.write(token)
                        sys.stdout.flush()
                        chunks.append(token)
                    if event.get("done"):
                        final_meta = event
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(chunks).strip(), _extract_ollama_stats(
                    final_meta, time.perf_counter() - t0
                )
        except urllib.error.HTTPError as exc:
            if exc.code == 500 and attempt == 0 and evict_ollama_blob_page_cache() > 0:
                print(
                    "[info] Evicted stale Ollama model page cache (Jetson UMA) and retrying...",
                    file=sys.stderr,
                )
                continue
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise SystemExit(
                f"Ollama HTTP {exc.code} ({base_url}): {detail or exc}"
            ) from exc
        except urllib.error.URLError as exc:
            raise SystemExit(
                f"Ollama request failed ({base_url}). "
                f"Is Ollama running? Try: ollama serve\n{exc}"
            ) from exc

    raise SystemExit("Ollama request failed after retry.")


def _extract_ollama_stats(body: dict[str, Any], wall_s: float) -> dict[str, Any]:
    eval_count = int(body.get("eval_count") or 0)
    eval_ns = int(body.get("eval_duration") or 0)
    tok_per_s = (eval_count / (eval_ns / 1e9)) if eval_ns > 0 else 0.0
    return {
        "llm_wall_s": wall_s,
        "eval_tokens": eval_count,
        "tok_per_s": tok_per_s,
    }


def print_sources(hits: list[dict[str, Any]]) -> None:
    print("\nSOURCES")
    print("-------")
    for i, h in enumerate(hits, start=1):
        page = f", p.{h['page']}" if h["page"] is not None else ""
        fts = " +kw" if h.get("fts_match") else ""
        review = " [NEEDS_REVIEW]" if h.get("edibility_claim_review") else ""
        print(
            f"[{i}] dist={h['distance']:.4f} (eff={h['effective_distance']:.4f}{fts})  "
            f"[{h['trust_tier']}]  {h['source_title']}{page}{review}"
        )
        print(f"    {h['chunk_id']}  {h['url']}")


def answer_once(
    db: sqlite3.Connection,
    model: TextEmbedding,
    question: str,
    *,
    args: argparse.Namespace,
) -> None:
    hits, timing = retrieve(
        db,
        model,
        question,
        k=args.k,
        prefer_high_trust=not args.no_prefer_high_trust,
        use_fts=not args.no_fts,
    )
    if not hits:
        print("No retrieval hits.")
        return

    best_dist = min(h["distance"] for h in hits)
    print_sources(hits)

    if args.retrieve_only:
        print("\n--- retrieve-only: skipping LLM ---")
        for i, h in enumerate(hits, start=1):
            print(f"\n[{i}] {h['chunk_id']}\n{h['text'][:500]}...")
        if args.stats:
            print(
                f"\n[stats] embed={timing['embed_s']*1000:.1f}ms "
                f"search={timing['search_s']*1000:.1f}ms best_dist={best_dist:.4f}"
            )
        return

    if args.max_distance > 0 and best_dist > args.max_distance:
        print("\nANSWER")
        print("------")
        print(
            "I don't have reliable information on that topic in my offline survival library "
            f"(closest match distance {best_dist:.3f} > threshold {args.max_distance:.3f})."
        )
        return

    system, user = build_prompt(question, hits)
    print(f"\nANSWER ({args.model})")
    print("------")
    answer, llm_stats = ollama_chat(
        base_url=args.ollama_url,
        model=args.model,
        system=system,
        user=user,
        num_ctx=args.num_ctx,
        use_mmap=args.use_mmap,
        stream=not args.no_stream,
    )
    if args.no_stream:
        print(answer)

    if args.stats:
        print(
            f"\n[stats] embed={timing['embed_s']*1000:.1f}ms "
            f"search={timing['search_s']*1000:.1f}ms "
            f"llm={llm_stats['llm_wall_s']:.2f}s "
            f"({llm_stats['eval_tokens']} tok @ {llm_stats['tok_per_s']:.1f} tok/s)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask Pocket Crockett using offline RAG + Ollama"
    )
    parser.add_argument("question", nargs="?", help="Survival / preparedness question")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help="Top-k chunks (default 5)")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive session (keeps embedder warm in RAM)",
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Print retrieved chunks without calling the LLM",
    )
    parser.add_argument(
        "--no-prefer-high-trust",
        action="store_true",
        help="Disable high-trust preference when ranking hits",
    )
    parser.add_argument(
        "--no-fts",
        action="store_true",
        help="Disable SQLite FTS5 keyword boost",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=DEFAULT_MAX_DISTANCE,
        help=f"Refuse answer if best vector L2 distance exceeds this (0 disables; default {DEFAULT_MAX_DISTANCE})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_OLLAMA_MODEL,
        help=f"Ollama model (default: {DEFAULT_OLLAMA_MODEL})",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama base URL (default: {DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=DEFAULT_NUM_CTX,
        help=f"Ollama context window size (default: {DEFAULT_NUM_CTX})",
    )
    parser.add_argument(
        "--use-mmap",
        action="store_true",
        help="Enable Ollama mmap (disabled by default to avoid Jetson Tegra UMA page-cache OOMs)",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DB_PATH,
        help=f"Path to survive.sqlite (default: {DB_PATH})",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Offline fastembed cache dir (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading the embedding model if not present in cache_dir",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Wait for full Ollama response instead of streaming tokens",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print retrieval and LLM timing telemetry",
    )
    args = parser.parse_args()

    db = open_db(args.db_path)
    meta = index_meta(db)
    emb_name = meta.get("embedding_model", DEFAULT_MODEL)
    model = load_embedder(
        emb_name,
        cache_dir=args.cache_dir,
        allow_download=args.allow_download,
    )

    try:
        if args.chat or (not args.question and sys.stdin.isatty()):
            print(f"Pocket Crockett offline RAG ({emb_name} + {args.model}). Ctrl-D or 'exit' to quit.")
            while True:
                try:
                    q = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not q or q.lower() in {"exit", "quit", ":q"}:
                    break
                answer_once(db, model, q, args=args)
            return

        question = args.question
        if not question:
            question = sys.stdin.read().strip()
        if not question:
            parser.error("question required (arg, stdin, or --chat)")

        print(f"Index: {args.db_path} ({meta.get('chunk_count', '?')} chunks)")
        print(f"Embedder: {emb_name}")
        print(f"Question: {question}")
        answer_once(db, model, question, args=args)
    finally:
        db.close()


if __name__ == "__main__":
    main()
