#!/usr/bin/env python3
"""Build a local offline sqlite-vec + FTS5 RAG index from text/rag_chunks/*.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

import sqlite_vec
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_DIR = ROOT / "text" / "rag_chunks"
PKG_DIR = Path(__file__).resolve().parent
DB_PATH = PKG_DIR / "index" / "survive.sqlite"
DEFAULT_CACHE_DIR = Path(os.environ.get("FASTEMBED_CACHE_PATH", PKG_DIR / "models"))
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_chunks(chunks_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(chunks_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if "chunk_id" not in chunk or "text" not in chunk:
                    raise ValueError(f"Bad chunk in {path}:{line_no}")
                rows.append(chunk)
    return rows


def build_index(
    *,
    chunks_dir: Path = CHUNKS_DIR,
    db_path: Path = DB_PATH,
    model_name: str = MODEL_NAME,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = 32,
    local_files_only: bool = False,
) -> Path:
    if not chunks_dir.is_dir():
        raise SystemExit(f"Missing chunks dir: {chunks_dir}")

    chunks = load_chunks(chunks_dir)
    if not chunks:
        raise SystemExit(f"No chunks found under {chunks_dir}")

    print(f"Loaded {len(chunks)} chunks from {chunks_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    model = TextEmbedding(
        model_name=model_name,
        cache_dir=str(cache_dir),
        local_files_only=local_files_only,
    )
    t_load = time.perf_counter() - t0
    print(f"Loaded embedder {model_name} (cache={cache_dir}) in {t_load:.2f}s")

    t1 = time.perf_counter()
    from tqdm import tqdm

    embeddings = list(
        tqdm(
            model.passage_embed(
                (c["text"] for c in chunks),
                batch_size=batch_size,
            ),
            total=len(chunks),
            desc="Embedding chunks",
            unit="chunk",
        )
    )
    t_embed = time.perf_counter() - t1
    dim = len(embeddings[0])
    print(
        f"Embedded {len(embeddings)} chunks (dim={dim}) in {t_embed:.2f}s "
        f"({len(embeddings) / max(t_embed, 1e-6):.1f} chunks/s)"
    )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(db_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    db = sqlite3.connect(tmp_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)

    db.execute(
        """
        CREATE TABLE chunks (
          rowid INTEGER PRIMARY KEY,
          chunk_id TEXT NOT NULL UNIQUE,
          text TEXT NOT NULL,
          source_title TEXT,
          source_id TEXT,
          license TEXT,
          topic TEXT,
          page INTEGER,
          trust_tier TEXT,
          url TEXT,
          edibility_claim_review TEXT
        )
        """
    )
    db.execute(
        f"""
        CREATE VIRTUAL TABLE chunk_vec USING vec0(
          embedding float[{dim}]
        )
        """
    )
    db.execute(
        """
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
          text,
          source_title,
          content='chunks',
          content_rowid='rowid',
          tokenize='porter unicode61'
        )
        """
    )
    db.execute(
        """
        CREATE TABLE index_meta (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        )
        """
    )
    db.executemany(
        "INSERT INTO index_meta(key, value) VALUES (?, ?)",
        [
            ("embedding_backend", "fastembed"),
            ("embedding_model", model_name),
            ("embedding_dim", str(dim)),
            ("normalize_embeddings", "true"),
            ("has_fts5", "true"),
            ("chunk_count", str(len(chunks))),
            ("source", str(chunks_dir)),
        ],
    )

    for i, (chunk, vec) in enumerate(zip(chunks, embeddings, strict=True), start=1):
        db.execute(
            """
            INSERT INTO chunks (
              rowid, chunk_id, text, source_title, source_id, license,
              topic, page, trust_tier, url, edibility_claim_review
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                i,
                chunk["chunk_id"],
                chunk["text"],
                chunk.get("source_title"),
                chunk.get("source_id"),
                chunk.get("license"),
                json.dumps(chunk.get("topic") or []),
                chunk.get("page"),
                chunk.get("trust_tier"),
                chunk.get("url"),
                chunk.get("edibility_claim_review"),
            ),
        )
        db.execute(
            "INSERT INTO chunk_vec(rowid, embedding) VALUES (?, ?)",
            (i, sqlite_vec.serialize_float32(vec.tolist())),
        )

    db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    db.commit()
    db.close()

    tmp_path.replace(db_path)
    size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {len(chunks)} vectors + FTS5 index → {db_path} ({size_mb:.2f} MiB)")
    return db_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    parser.add_argument("--db-path", type=Path, default=DB_PATH)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require embedding model to already exist in cache_dir",
    )
    args = parser.parse_args()

    build_index(
        chunks_dir=args.chunks_dir,
        db_path=args.db_path,
        model_name=args.model,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        local_files_only=args.offline,
    )


if __name__ == "__main__":
    main()
