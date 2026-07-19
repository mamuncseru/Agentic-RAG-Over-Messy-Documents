# Roadmap — agentic_rag_over_messy_real_documents

Project #3 in the `my_ten_agentic_ai` series: an **agentic RAG pipeline** over a folder
of messy, real-world PDFs. One commit per phase; boxes get checked in the same commit
that completes the phase.

## Architecture at a glance

```
folder of PDFs
   │  PyMuPDF: text blocks + find_tables() → table-aware chunks (tables stay atomic, as markdown)
   ▼
Chunk store ──► BM25 (rank-bm25)  ─┐
   │                               ├─► Reciprocal Rank Fusion ─► top-k chunks
   └────────► Qdrant (embedded,   ─┘
              dense vectors: FastEmbed, hash-embedder fallback offline)

question ─► [retrieval decision] ─► search ─► [relevance grade]
                 │ no-retrieval          low │        │ ok
                 ▼                           ▼        ▼
           direct answer            [query rewrite]  [answer + chunk-level citations]
                                    (≤2 rounds, then)      │ low confidence
                                                           ▼
                                                      [refusal path]
```

Every bracketed step is a structured-output call on the raw Anthropic SDK
(`claude-opus-4-8`, `client.messages.parse` + Pydantic). No API key on this machine →
tests and the demo run fully offline against a mocked client; live mode works as soon
as `ANTHROPIC_API_KEY` is set.

## Phases

- [x] **Phase 0 — Scaffold**: git repo, venv, deps, package skeleton (`src/agentic_rag`),
      config, `.env.example`, this roadmap.
- [x] **Phase 1 — Messy sample corpus**: `scripts/make_sample_pdfs.py` generates a small
      folder of deliberately messy PDFs with PyMuPDF (multi-column text, tables that span
      rows, footers/headers, inconsistent formatting) so the whole pipeline is exercisable
      offline; real PDFs can be dropped into `data/raw_pdfs/` at any time.
- [x] **Phase 2 — Table-aware extraction & chunking**: PyMuPDF extraction that detects
      tables (`page.find_tables()`), renders them as markdown chunks kept atomic, strips
      repeating headers/footers, and chunks prose by layout blocks with overlap. Unit
      tests over the generated corpus.
- [ ] **Phase 3 — Hybrid search**: embedded Qdrant collection (dense vectors) + BM25
      index over the same chunks, fused with Reciprocal Rank Fusion; embedder protocol
      with FastEmbed default and a deterministic hashing fallback for offline
      environments. Unit tests.
- [ ] **Phase 4 — Agentic layer**: structured-output steps — retrieval decision, relevance
      grading, query rewriting on low-relevance results, answer generation with
      chunk-level citations, refusal when confidence is low. Tests with a mocked
      Anthropic client.
- [ ] **Phase 5 — Pipeline & CLI**: orchestrator wiring the steps with per-run JSONL
      trace; `ingest` and `ask` CLI commands.
- [ ] **Phase 6 — Eval set**: 30 questions over the sample corpus with graded gold
      answers (answerable, table-lookup, multi-doc, and unanswerable-by-design), plus an
      eval runner: offline heuristic grading (citation + key-fact checks) and an optional
      LLM-judge mode for live runs.
- [ ] **Phase 7 — Polish**: README walkthrough, offline demo script, full test pass.
