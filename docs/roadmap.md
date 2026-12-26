# Roadmap

All eight phases (Phases 0–7) are complete. Each phase was implemented and
committed in sequence, with tests added at every stage. The original phase
checklist is in
[`ROADMAP.md`](https://github.com/mamuncseru/Agentic-RAG-Over-Messy-Documents/blob/main/ROADMAP.md)
in the repository.

| Phase | Scope | Commit | Status |
| --- | --- | --- | --- |
| 0 | Scaffold: package skeleton (`src/agentic_rag`), config, deps, `.env.example`, roadmap | `d950e29` | ✅ Done |
| 1 | Messy sample-PDF corpus generator (`scripts/make_sample_pdfs.py`, 4 docs) | `48ac237` | ✅ Done |
| 2 | Table-aware extraction (`page.find_tables()`) and section-aware chunking with atomic table chunks | `f9e00a5` | ✅ Done |
| 3 | Hybrid search: BM25 + embedded Qdrant dense vectors with RRF fusion, FastEmbed + hash fallback | `881e228` | ✅ Done |
| 4 | Agentic layer: retrieval decision, relevance grading, query rewriting, cited answers, refusal paths | `f9f6bf2` | ✅ Done |
| 5 | Pipeline orchestration, `ingest` / `ask` CLI, per-run trace artifacts (`jsonl` + `json` + `md`) | `44d0b0e` | ✅ Done |
| 6 | 30-question eval set with graded gold answers, heuristic + LLM-judge grading, offline retrieval eval | `b331338` | ✅ Done |
| 7 | Offline demo covering all three agent paths, full README walkthrough, 46-test pass | `c9344a5` | ✅ Done |

## Design notes & natural extensions

- **Live evaluation run**: the build machine had no `ANTHROPIC_API_KEY`, so the
  30-question live eval (`eval/run_eval.py --judge`) is ready to run as soon as
  a key is exported.
- **Borderless or scanned tables**: `extraction.py` relies on PyMuPDF's
  `page.find_tables()` for ruled tables and `page.get_text("blocks")` for
  embedded text. Extending to scanned PDFs would add an OCR pass before
  `extract_elements()`.
- **Multi-turn conversation**: `AgenticRAG.ask()` currently handles one
  self-contained question per call and writes one trace folder per run.
