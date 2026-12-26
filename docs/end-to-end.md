# End-to-End Guide

The pipeline runs in two phases: **ingestion** (PDFs → atomic table and prose
chunks → persistent hybrid index) and **agentic question answering** (routing →
hybrid retrieval → relevance grading → optional query rewriting → cited answer
or refusal → audit trace).

```mermaid
flowchart LR
  A["data/raw_pdfs/*.pdf"] --> B["extraction.py<br/>PyMuPDF + find_tables()"]
  B --> C["chunking.py<br/>atomic tables + prose"]
  C --> D["index.py<br/>BM25 + Qdrant + RRF"]
  D --> E["agent.py<br/>RetrievalDecision"]
  E -->|direct / refuse| Z["RagResult + trace.py"]
  E -->|retrieve| F["HybridIndex.search()"]
  F --> G["RelevanceGrade"]
  G -->|insufficient, <=2x| H["QueryRewrite"]
  H --> F
  G -->|sufficient| I["DraftAnswer + citation check"]
  G -->|exhausted| Z
  I --> Z
```

| Stage | Entry point / module | Output | Needs |
| --- | --- | --- | --- |
| Sample corpus generation | `scripts/make_sample_pdfs.py` | `data/raw_pdfs/*.pdf` (4 PDFs) | CPU, offline |
| Table-aware extraction | `agentic_rag.extraction.extract_elements` | `list[Element]` (tables + stripped prose) | CPU, offline |
| Section-aware chunking | `agentic_rag.chunking.chunk_folder` | `list[Chunk]` (29 chunks, 6 tables) | CPU, offline |
| Hybrid index build | `agentic-rag ingest` (`pipeline.ingest`) | `data/index/{chunks.jsonl, meta.json, qdrant/}` | CPU; FastEmbed or hash |
| Offline demo | `examples/offline_demo.py` | Console walkthrough of all 3 paths | CPU, offline |
| Live question answering | `agentic-rag ask "..."` (`pipeline.answer_question`) | `runs/<ts>_<slug>/{trace.jsonl, result.json, result.md}` | `ANTHROPIC_API_KEY` |
| Offline retrieval eval | `eval/run_eval.py --retrieval-only` | JSON hit-rate report (24 answerable questions) | CPU, offline |
| Full live eval (+ judge) | `eval/run_eval.py [--judge]` | `runs/eval_<ts>/{results.jsonl, report.md}` | `ANTHROPIC_API_KEY` |

---

## 1. Prepare a PDF folder

Generate the deterministic 4-document sample corpus (or drop your own `.pdf`
files into `data/raw_pdfs/`):

```bash
.venv/bin/python scripts/make_sample_pdfs.py
```

This creates:

- `northwind_energy_annual_report_2024.pdf` (2 pages: 2 ruled tables, two-column
  operations section, repeating header/footer)
- `aurora_analytics_q3_2024_ops_review.pdf` (2 pages: 2 ruled tables, repeating
  header/footer)
- `alder_creek_water_quality_2024.pdf` (1 page: 1 ruled table, footnote,
  repeating header/footer)
- `meridian_msa_summary.pdf` (1 page: 1 ruled table, repeating header/footer)

## 2. Ingest into the hybrid index

```bash
.venv/bin/agentic-rag ingest
```

Under the hood, `pipeline.ingest()`:

1. Calls `chunk_folder(config.raw_pdf_dir, config)` to run PyMuPDF table
   detection, header/footer band stripping (`HEADER_BAND = 58`,
   `FOOTER_BAND = 58`), and section-aware prose packing (`max_chunk_chars = 1600`,
   `chunk_overlap_chars = 200`).
2. Resolves the embedder (`auto` tries `FastEmbedEmbedder` with
   `BAAI/bge-small-en-v1.5`, falling back to `HashingEmbedder` if unavailable).
3. Upserts all chunk vectors into an embedded Qdrant collection (`chunks`,
   cosine distance) under `data/index/qdrant/`, and writes `chunks.jsonl` and
   `meta.json`. The BM25 index is rebuilt in memory from `chunks.jsonl` on load.

Override the data directory or embedder from the CLI or environment:

```bash
.venv/bin/agentic-rag --data-dir /tmp/my_corpus ingest --embedder hash
```

## 3. Exercise the agent loop offline

Before spending API credits, verify all three paths of `AgenticRAG.ask()` with
the offline demo:

```bash
.venv/bin/python examples/offline_demo.py
```

Only the LLM calls are replaced by `ScriptedLLM`; PDF extraction, chunking,
BM25, Qdrant, RRF fusion, citation validation, and refusal logic all execute
for real.

## 4. Ask questions live

Export `ANTHROPIC_API_KEY` (and optionally `AGENTIC_RAG_MODEL`, default
`claude-opus-4-8`) and run:

```bash
.venv/bin/agentic-rag ask "What was Northwind's Generation revenue in FY2024?"
```

Useful flags:

- `--json` — print the full `RagResult` dataclass as formatted JSON.
- `--no-trace` — skip writing `runs/<timestamp>_<slug>/`.
- `--data-dir <path>` — query an index stored outside `data/`.

Each step in `AgenticRAG.ask()` calls `LLM.structured()`, which invokes
`client.messages.parse(..., thinking={"type": "adaptive"}, output_format=schema)`
and logs the validated Pydantic payload into `result.steps`.

## 5. Inspect the audit trace

Unless `--no-trace` is passed, `trace.write_trace()` writes three files per run
under `runs/<YYYYMMDD_HHMMSS>_<slug>/`:

- `trace.jsonl` — one JSON object per step (`retrieval_decision`, `search`,
  `relevance_grade`, `query_rewrite`, `draft_answer`).
- `result.json` — the complete `RagResult` payload.
- `result.md` — a human-readable summary with the answer, citation table, and
  queries tried.

See [Inspecting run traces](guides/run-traces.md) for the exact format.

## 6. Evaluate against the 30-question benchmark

Offline retrieval evaluation (scores all 24 answerable questions against their
gold documents at `top_k = 6`):

```bash
.venv/bin/python eval/run_eval.py --retrieval-only --top-k 6
```

Full live evaluation (runs all 30 questions through `AgenticRAG.ask()`, grades
key facts, citations, and refusals, and optionally adds a `JudgeVerdict` LLM
judge):

```bash
.venv/bin/python eval/run_eval.py --judge
```

Results are written to `runs/eval_<YYYYMMDD_HHMMSS>/{results.jsonl, report.md}`.
