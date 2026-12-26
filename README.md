# Agentic RAG Over Messy Real Documents

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-ea580c)](https://mamuncseru.github.io/Agentic-RAG-Over-Messy-Documents/)
![Status](https://img.shields.io/badge/status-complete-22c55e)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)

Project #3 in the `my_ten_agentic_ai` series: an **agentic RAG pipeline** over
a folder of messy real-world PDFs, built on the raw Anthropic SDK with no
orchestration framework. It extracts ruled tables atomically as markdown, strips
repeating headers and footers, searches with hybrid BM25 + embedded Qdrant
vectors, decides *whether* to retrieve, grades what came back, rewrites weak
queries, cites every claim at chunk level, and refuses when it is not confident
or grounded.

📖 **Documentation:** <https://mamuncseru.github.io/Agentic-RAG-Over-Messy-Documents/>

## The question

> Naive RAG splits tables in half, retrieves on-topic chunks that lack the
> asked-for fact, and returns uncited or fabricated answers when the corpus has
> nothing to say. Can a small, framework-free loop over structured outputs fix
> all four — and stay fully testable offline?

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
`client.messages.parse` + Pydantic, adaptive thinking). Every run writes an
audit trace: `runs/<ts>_<question>/{trace.jsonl, result.json, result.md}`.

## Headline result

On the 4-document messy sample corpus (29 chunks: 23 prose + 6 atomic tables)
and the 30-question graded eval set (`eval/questions.jsonl`):

| Evaluation | Configuration | Result |
| --- | --- | --- |
| Offline retrieval (`eval/run_eval.py --retrieval-only`) | FastEmbed (`BAAI/bge-small-en-v1.5`, top-6) | **100%** hit rate (24/24), 0 multi-doc misses |
| Offline retrieval (`HashingEmbedder`, top-6) | Deterministic 384-dim word/char-3gram hash | **100%** hit rate (24/24), 0 multi-doc misses |
| Test suite (`pytest`) | Fully offline, scripted structured outputs | **46 / 46** passing |
| Live end-to-end eval (`eval/run_eval.py --judge`) | Requires `ANTHROPIC_API_KEY` | Ready to run; not executed on this offline machine |

See [Results](https://mamuncseru.github.io/Agentic-RAG-Over-Messy-Documents/results/)
for the full corpus breakdown, eval category mix, and offline demo transcript.

## Quick start

```bash
git clone https://github.com/mamuncseru/Agentic-RAG-Over-Messy-Documents.git
cd Agentic-RAG-Over-Messy-Documents
python3.11 -m venv .venv
.venv/bin/pip install -e . && .venv/bin/pip install pytest fastembed

.venv/bin/python scripts/make_sample_pdfs.py   # or drop your own PDFs in data/raw_pdfs/
.venv/bin/agentic-rag ingest                   # extract → chunk → index (FastEmbed if available)

# offline (no API key):
.venv/bin/pytest                               # 46 tests, fully offline
.venv/bin/python examples/offline_demo.py      # happy / rewrite / refusal paths
.venv/bin/python eval/run_eval.py --retrieval-only

# live (needs ANTHROPIC_API_KEY):
.venv/bin/agentic-rag ask "What was Northwind's Generation revenue in FY2024?"
.venv/bin/python eval/run_eval.py --judge      # full eval + LLM judge, report in runs/
```

## What makes it "agentic"

| Step | Schema | Behaviour |
| --- | --- | --- |
| Retrieval decision | `RetrievalDecision` | `retrieve` / `answer_directly` (greetings, meta) / `refuse` |
| Relevance grade | `RelevanceGrade` | "on-topic isn't enough" — the asked-for fact must be present |
| Query rewrite | `QueryRewrite` | up to 2 rewrites when the grade is insufficient |
| Draft answer | `DraftAnswer` | chunk-level citations `[doc#p1.t0]` + self-reported confidence |
| Refusal paths | — | grader never satisfied · model says unanswerable · confidence < 0.4 · **no valid citation** (hallucinated IDs are stripped; an uncited answer is never returned) |

## The eval set

30 questions over the sample corpus with graded gold answers
(`eval/questions.jsonl`): **8 table-lookup** (the fact exists only inside a
table), **12 single-fact**, **4 multi-document** (citations must span every gold
document), and **6 unanswerable-by-design** (the only passing outcome is a
refusal). Grading is mechanical and offline-capable — normalized key-fact groups
must appear in the answer and citations must point at the right documents — with
an optional LLM judge (`--judge`) comparing against the gold answer in live
mode. The retrieval layer alone is scored by `--retrieval-only`; on this corpus
it reaches a 100% top-6 hit rate with FastEmbed (and ≥90% is enforced in tests
even for the hash fallback).

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 0 | Scaffold, config, `.env.example`, roadmap | ✅ Done |
| 1 | Messy sample PDF corpus generator (4 docs) | ✅ Done |
| 2 | Table-aware extraction (`find_tables`) & section-aware chunking | ✅ Done |
| 3 | Hybrid search (embedded Qdrant + BM25 + RRF, FastEmbed + hash fallback) | ✅ Done |
| 4 | Agentic loop (decide, grade, rewrite, cite, refuse) | ✅ Done |
| 5 | Pipeline orchestration, `ingest`/`ask` CLI, per-run traces | ✅ Done |
| 6 | 30-question eval set, heuristic + LLM-judge grading, retrieval eval | ✅ Done |
| 7 | Offline demo covering all three agent paths, README walkthrough | ✅ Done |

The full phase plan and design notes are in [ROADMAP.md](ROADMAP.md).

## Layout

```
scripts/make_sample_pdfs.py   deterministic messy corpus: ruled tables, repeating
                              headers/footers, two-column text, footnotes (4 docs)
src/agentic_rag/
  config.py                   central config from environment with sane defaults
  extraction.py               PyMuPDF: find_tables() → markdown; header/footer strip
  chunking.py                 atomic table chunks + section-aware prose packing
  embeddings.py               FastEmbed (local ONNX) with deterministic hash fallback
  index.py                    embedded Qdrant + BM25 + RRF fusion, persisted to disk
  llm.py / agent.py           structured-output steps + the agent loop
  pipeline.py / cli.py        ingest / ask CLI, end-to-end wiring
  trace.py                    per-run trace artifacts (trace.jsonl, result.json, result.md)
  evaluation.py               eval harness (heuristic grading + optional LLM judge)
eval/questions.jsonl          30 questions with graded gold answers
eval/run_eval.py              offline retrieval eval or full live eval
examples/offline_demo.py      all three agent paths, no API key needed
tests/                        46 offline unit and integration tests
docs/                         this project's documentation site
```

## Notes

- **Offline-first**: the machine this was built on has no `ANTHROPIC_API_KEY`,
  so every LLM-dependent path is tested against scripted structured outputs; the
  SDK surface (`messages.parse`, `output_format`, adaptive thinking) is verified
  by signature.
- **Real PDFs welcome**: the sample corpus is generated (deterministic facts so
  the eval can grade), but `ingest` runs on anything you put in
  `data/raw_pdfs/`; the eval set only applies to the sample corpus.
- Qdrant runs **embedded** (no server); the index persists under `data/index/`.

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
