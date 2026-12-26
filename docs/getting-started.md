# Getting Started

This page takes you from a fresh clone to an ingested corpus, a passing test
suite, an offline end-to-end demo, and a scored retrieval benchmark in a few
minutes. Nothing here needs a GPU, a database server, or an API key.

---

## Requirements

- **Python 3.11 or later** (`requires-python = ">=3.11"` in `pyproject.toml`).
- Core runtime dependencies: `pymupdf>=1.24`, `qdrant-client>=1.9`,
  `rank-bm25>=0.2`, `anthropic>=0.40`, `pydantic>=2.7`.
- Optional: `fastembed>=0.3` for local ONNX dense embeddings
  (`BAAI/bge-small-en-v1.5`, 384-dim). If `fastembed` is not installed or
  cannot download model weights, the pipeline automatically falls back to
  `HashingEmbedder`.
- Optional: `ANTHROPIC_API_KEY` only when running live question answering
  (`agentic-rag ask`) or the full live evaluation (`eval/run_eval.py`).

## Install

```bash
git clone https://github.com/mamuncseru/Agentic-RAG-Over-Messy-Documents.git
cd Agentic-RAG-Over-Messy-Documents

python3.11 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/pip install pytest fastembed
```

Installing with `pip install -e .` registers the `agentic-rag` console script
(`agentic_rag.cli:main`) and makes `agentic_rag` importable without setting
`PYTHONPATH`.

---

## Step 1: Run the test suite

```bash
.venv/bin/pytest
```

You should see **46 passed** (fully offline, no API key or network needed). The
test suite covers:

- `tests/test_corpus.py` — sample PDF generation and layout invariants.
- `tests/test_chunking.py` — table extraction, header/footer stripping, atomic
  table chunks, and prose overlap.
- `tests/test_hybrid_search.py` — embedded Qdrant + BM25 indexing, persistence,
  and Reciprocal Rank Fusion.
- `tests/test_agent.py` — retrieval decision, relevance grading, query
  rewriting, citation validation, and all five refusal paths.
- `tests/test_pipeline.py` — `ingest`, `load_agent`, CLI flags, and per-run
  trace artifacts.
- `tests/test_eval.py` — 30-question eval integrity, heuristic grading, and
  offline retrieval hit rate (asserts `>= 90%` even with the hashing fallback).

## Step 2: Generate the sample corpus and ingest it

```bash
.venv/bin/python scripts/make_sample_pdfs.py
.venv/bin/agentic-rag ingest
```

`make_sample_pdfs.py` writes four deliberately messy PDFs into `data/raw_pdfs/`
(ruled tables, repeating headers/footers, two-column layout, footnotes).
`agentic-rag ingest` extracts elements, chunks them, embeds them, and persists
the hybrid index to `data/index/`:

```text
Ingest complete:
  documents: 4
  chunks: 29
  table_chunks: 6
  embedder: fastembed
  index_dir: data/index
```

To force the offline hashing embedder instead of FastEmbed:

```bash
.venv/bin/agentic-rag ingest --embedder hash
```

## Step 3: Run the offline demo

```bash
.venv/bin/python examples/offline_demo.py
```

This runs real PDF extraction, real chunking, and real hybrid retrieval over
the corpus, with scripted structured outputs standing in for Claude so you can
watch all three agent paths execute:

1. **Happy path** — retrieves the Northwind revenue table
   (`northwind_energy_annual_report_2024#p1.t0`) and answers with a chunk-level
   citation.
2. **Rewrite path** — first grade is insufficient (`"old lead pipes"`), rewrites
   to `"lead service line inventory replacement Alder Creek"`, and answers with
   citation `alder_creek_water_quality_2024#p1.c3`.
3. **Refusal path** — asks for Northwind FY2021 revenue (the table starts at
   FY2022), exhausts both rewrites, and refuses cleanly.

## Step 4: Score retrieval offline

```bash
.venv/bin/python eval/run_eval.py --retrieval-only
```

```json
{
  "questions": 24,
  "top_k": 6,
  "hit_rate": 1.0,
  "misses": [],
  "multi_doc_full_coverage_misses": []
}
```

## Step 5: Ask a live question (optional)

Once `ANTHROPIC_API_KEY` is set in your environment (see `.env.example`):

```bash
export ANTHROPIC_API_KEY="your-key-here"
.venv/bin/agentic-rag ask "What was Northwind's Generation revenue in FY2024?"
```

Every live run prints the status, confidence, answer, and chunk-level citations,
and writes an audit trace under `runs/<timestamp>_<slug>/`.

---

## What next

- Follow the complete dataflow in the [End-to-End Guide](end-to-end.md).
- Work through the hands-on [Tutorials](tutorials/index.md).
- Read [Concepts](concepts.md) for the extraction, RRF, and refusal mechanics.
- Drop in your own documents with [Using your own PDFs](guides/custom-pdfs.md).
