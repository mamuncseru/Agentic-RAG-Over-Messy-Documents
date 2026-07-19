# Agentic RAG over Messy Real Documents

Project #3 in the `my_ten_agentic_ai` series: an **agentic RAG pipeline** over a folder
of PDFs, built on the raw Anthropic SDK — no framework. It handles the mess of real
documents (ruled tables, repeating headers/footers, multi-column text) and behaves like
an agent, not a lookup: it decides *whether* to retrieve, grades what came back,
rewrites weak queries, cites every claim at chunk level, and refuses when it isn't
confident.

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
                                    (≤2 rounds, then)      │ low confidence / ungrounded
                                                           ▼
                                                      [refusal path]
```

Every bracketed step is one structured-output call (`claude-opus-4-8`,
`client.messages.parse` + Pydantic, adaptive thinking). Every run writes an audit
trace: `runs/<ts>_<question>/{trace.jsonl, result.json, result.md}`.

## What makes it "agentic"

| Step | Schema | Behaviour |
|---|---|---|
| Retrieval decision | `RetrievalDecision` | retrieve / answer directly (greetings, meta) / refuse |
| Relevance grade | `RelevanceGrade` | "on-topic isn't enough" — the asked-for fact must be present |
| Query rewrite | `QueryRewrite` | up to 2 rewrites when the grade is insufficient |
| Draft answer | `DraftAnswer` | chunk-level citations `[doc#p1.t0]` + self-reported confidence |
| Refusal paths | — | grader never satisfied · model says unanswerable · confidence < 0.4 · **no valid citation** (hallucinated ids are stripped; an uncited answer is never returned) |

## Layout

```
scripts/make_sample_pdfs.py   deterministic messy corpus: ruled tables, repeating
                              headers/footers, two-column text, footnotes (4 docs)
src/agentic_rag/
  extraction.py               PyMuPDF: find_tables() → markdown; header/footer strip
  chunking.py                 atomic table chunks + section-aware prose packing
  embeddings.py               FastEmbed (local ONNX) with deterministic hash fallback
  index.py                    embedded Qdrant + BM25 + RRF fusion, persisted to disk
  llm.py / agent.py           structured-output steps + the agent loop
  pipeline.py / cli.py        ingest / ask, per-run traces
  evaluation.py               eval harness (heuristic grading + optional LLM judge)
eval/questions.jsonl          30 questions with graded gold answers
eval/run_eval.py              offline retrieval eval or full live eval
examples/offline_demo.py      all three agent paths, no API key needed
```

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e . && .venv/bin/pip install pytest fastembed

.venv/bin/python scripts/make_sample_pdfs.py   # or drop your own PDFs in data/raw_pdfs/
.venv/bin/agentic-rag ingest                   # extract → chunk → index (FastEmbed if available)

# offline (no key):
.venv/bin/pytest                               # 46 tests, fully offline
.venv/bin/python examples/offline_demo.py      # happy / rewrite / refusal paths
.venv/bin/python eval/run_eval.py --retrieval-only

# live (needs ANTHROPIC_API_KEY):
.venv/bin/agentic-rag ask "What was Northwind's Generation revenue in FY2024?"
.venv/bin/python eval/run_eval.py --judge      # full eval + LLM judge, report in runs/
```

## The eval set

30 questions over the sample corpus with graded gold answers
(`eval/questions.jsonl`): **8 table-lookup** (the fact exists only inside a table),
**12 single-fact**, **4 multi-document** (citations must span every gold document),
and **6 unanswerable-by-design** (the only passing outcome is a refusal). Grading is
mechanical and offline-capable — normalized key-fact groups must appear in the answer
and citations must point at the right documents — with an optional LLM judge
(`--judge`) comparing against the gold answer in live mode. The retrieval layer alone
is scored by `--retrieval-only`; on this corpus it reaches a 100% top-6 hit rate with
FastEmbed (and ≥90% is enforced in tests even for the hash fallback).

## Notes

- **Offline-first**: the machine this was built on has no `ANTHROPIC_API_KEY`, so every
  LLM-dependent path is tested against scripted structured outputs; the SDK surface
  (`messages.parse`, `output_format`, adaptive thinking) is verified by signature.
- **Real PDFs welcome**: the sample corpus is generated (deterministic facts so the
  eval can grade), but `ingest` runs on anything you put in `data/raw_pdfs/`; the eval
  set only applies to the sample corpus.
- Qdrant runs **embedded** (no server); the index persists under `data/index/`.
