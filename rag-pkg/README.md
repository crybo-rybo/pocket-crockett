# rag-pkg — Pocket Crockett Offline RAG

Local, offline-first retrieval-augmented chat over the Pipeline A survival corpus in `text/rag_chunks/` (2,239 chunks across 17 license-verified sources).

- **Embeddings:** `fastembed` (`BAAI/bge-small-en-v1.5` via `onnxruntime`, CPU-only, ~170 MB venv — leaves Jetson GPU VRAM free for Ollama + TensorRT vision)
- **Vector + keyword store:** `sqlite-vec` + SQLite FTS5 → `index/survive.sqlite`
- **LLM:** [Ollama](https://ollama.com) on localhost (`qwen2.5:3b` default, or `llama3.2:3b` — both run 100% GPU on Jetson Orin Nano Super at ~20–22 tok/s)

## Setup

```bash
cd rag-pkg
uv sync
```

Install and start [Ollama](https://ollama.com), then pull a small instruct model:

```bash
ollama pull qwen2.5:3b
# or: ollama pull llama3.2:3b
```

## Build the offline index (once, while online to cache the embedder)

```bash
uv run python build-database.py
```

Reads every `../text/rag_chunks/*.jsonl` chunk (~2.2k), caches the ONNX embedder under `rag-pkg/models/` (gitignored), embeds passages with `BAAI/bge-small-en-v1.5`, and atomically writes `index/survive.sqlite` (gitignored) with both `chunk_vec` (`sqlite-vec`) and `chunks_fts` (SQLite FTS5).

After this step, `ask.py` runs **100% offline** (`local_files_only=True`).

## Ask a question (or start an interactive chat)

```bash
# Single question (streams from Ollama)
uv run python ask.py "How do I disinfect drinking water in an emergency?" --stats

# Interactive chat (keeps embedder warm in RAM — ~16ms retrieval on Jetson Orin Nano)
uv run python ask.py --chat --stats

# Retrieval only (debug ranking, no LLM)
uv run python ask.py --retrieve-only "How do I forge weld steel?"

# Different Ollama model
uv run python ask.py --model llama3.2:3b "What are the signs of heat exhaustion?"
```

## Safety & ranking behavior

- Prompt instructs the model to answer **only** from retrieved sources and cite `[1]`, `[2]`, …
- **Bounded trust-tier preference:** high-trust sources win close matches without burying genuinely relevant low-trust topics (e.g., blacksmithing, leatherwork, gardening).
- **Per-source cap:** low-trust books are capped at 2 chunks per source so oversized historical texts cannot crowd out modern government/medical guidance.
- **Distance floor:** out-of-domain queries beyond `--max-distance` refuse cleanly instead of feeding unrelated chunks to the LLM.
- Low-trust and `edibility_claim_review` hits are explicitly labeled in context; they are **never** treated as edibility or medical authority.

## Layout

```text
rag-pkg/
  build-database.py   # JSONL → sqlite-vec + FTS5 index (caches embedder locally)
  ask.py              # hybrid retrieve → prompt → streaming Ollama (+ --chat REPL)
  tests/test_rag.py   # unit tests for ranking, FTS query parsing, and prompt safety tags
  index/survive.sqlite  # generated, gitignored
  models/               # cached ONNX embedder, gitignored
  pyproject.toml
```
