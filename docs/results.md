# Results

All offline numbers below were measured directly on the repository's sample
corpus and 30-question eval set. Live end-to-end Claude runs require
`ANTHROPIC_API_KEY` and have not been executed on this offline build machine;
the live harness is tested end-to-end with scripted structured outputs.

---

## Sample corpus extraction

Running `scripts/make_sample_pdfs.py` followed by `agentic-rag ingest` produces
**29 chunks** (23 prose chunks and 6 atomic markdown table chunks) across 4
documents:

| Document (`doc_id`) | Pages | Prose chunks | Table chunks | Messy features tested |
| --- | --- | --- | --- | --- |
| `alder_creek_water_quality_2024` | 1 | 7 | 1 | Ruled contaminant table, footnote, repeating header/footer |
| `aurora_analytics_q3_2024_ops_review` | 2 | 6 | 2 | Two ruled tables (headcount, incidents), repeating header/footer |
| `meridian_msa_summary` | 1 | 5 | 1 | Ruled fee schedule table, repeating header/footer |
| `northwind_energy_annual_report_2024` | 2 | 5 | 2 | Two ruled tables (revenue, generation mix), two-column text, repeating header/footer |
| **Total** | **6** | **23** | **6** | **29 chunks total** |

---

## Offline retrieval benchmark

Measured with `.venv/bin/python eval/run_eval.py --retrieval-only --top-k 6`
over all 24 answerable questions in `eval/questions.jsonl` (6 unanswerable
questions are excluded from retrieval hit-rate scoring):

| Embedder | Dim | Questions | `top_k` | Hit rate | Multi-doc misses |
| --- | --- | --- | --- | --- | --- |
| `FastEmbedEmbedder` (`BAAI/bge-small-en-v1.5`) | 384 | 24 | 6 | **100%** (24 / 24) | **0** (4 / 4) |
| `HashingEmbedder` (offline word + char 3-gram) | 384 | 24 | 6 | **100%** (24 / 24) | **0** (4 / 4) |

`tests/test_eval.py` enforces `hit_rate >= 0.9` even for `HashingEmbedder` so
retrieval regressions are caught in CI without downloading model weights.

---

## 30-question eval set breakdown

`eval/questions.jsonl` contains 30 questions with graded gold answers:

| Category | Count | Grading requirement |
| --- | --- | --- |
| `table_lookup` | 8 | Fact exists only inside a ruled table; normalized key-fact match + gold-doc citation |
| `single_fact` | 12 | Prose fact; normalized key-fact match + gold-doc citation |
| `multi_doc` | 4 | Cross-document synthesis; `require_all_docs=True` — citations must cover **every** gold doc |
| `unanswerable` | 6 | `expect_refusal=True` — `status == "refused"` is the only passing outcome |
| **Total** | **30** | Offline heuristic grader + optional `--judge` LLM judge in live mode |

---

## Test suite summary

Running `.venv/bin/pytest` executes **46 tests** offline with **46 passed**:

| Test module | What it verifies |
| --- | --- |
| `tests/test_corpus.py` | 4 generated PDFs, page counts, ruled tables, repeating headers/footers |
| `tests/test_chunking.py` | Header/footer stripping, atomic markdown tables, no duplicate cell text, section breaks, overlap |
| `tests/test_hybrid_search.py` | BM25 + embedded Qdrant indexing, RRF scoring, disk persistence (`build` / `load`) |
| `tests/test_agent.py` | Direct answer, happy path, query rewrite loop, hallucinated-citation stripping, all 5 refusal paths, SDK call signature |
| `tests/test_pipeline.py` | `ingest()`, `load_agent()`, CLI `ingest` / `ask`, per-run `trace.jsonl` / `result.json` / `result.md` |
| `tests/test_eval.py` | 30-question category mix, gold-fact presence in PDFs, heuristic grading, `>= 90%` offline retrieval hit rate |

---

## Offline demo transcript

Output of `.venv/bin/python examples/offline_demo.py` (real extraction, real
chunking, real hybrid retrieval; scripted LLM step outputs):

```text
chunking + indexing (BM25 + Qdrant :memory:, hashing embedder) …
  29 chunks from 4 documents, 6 table chunks

Q1 (happy path): What was Northwind's Generation segment revenue in FY2024?
  status     : answered  (confidence 0.93)
  answer     : Generation segment revenue in FY2024 was $502.3 million [northwind_energy_annual_report_2024#p1.t0].
  cited      : northwind_energy_annual_report_2024#p1.t0  (northwind_energy_annual_report_2024, p.1)
  queries    : ["What was Northwind's Generation segment revenue in FY2024?"]
  steps      : ['retrieval_decision', 'search', 'relevance_grade', 'draft_answer']

Q2 (rewrite path): How many old lead pipes are left in the Alder Creek system?
  status     : answered  (confidence 0.88)
  answer     : 112 lead service lines remain, to be replaced by the end of 2027 [alder_creek_water_quality_2024#p1.c3].
  cited      : alder_creek_water_quality_2024#p1.c3  (alder_creek_water_quality_2024, p.1)
  queries    : ['How many old lead pipes are left in the Alder Creek system?', 'lead service line inventory replacement Alder Creek']
  steps      : ['retrieval_decision', 'search', 'relevance_grade', 'query_rewrite', 'search', 'relevance_grade', 'draft_answer']

Q3 (refusal path): What was Northwind Energy's total revenue in FY2021?
  status     : refused
  answer     : I couldn't find enough relevant material in the document corpus to answer this. Queries tried: ["What was Northwind Energy's total revenue in FY2021?", 'Northwind revenue 2021 annual report', 'Northwind historical revenue before 2022']. Last grader note: corpus has no pre-2022 data
  queries    : ["What was Northwind Energy's total revenue in FY2021?", 'Northwind revenue 2021 annual report', 'Northwind historical revenue before 2022']
  steps      : ['retrieval_decision', 'search', 'relevance_grade', 'query_rewrite', 'search', 'relevance_grade', 'query_rewrite', 'search', 'relevance_grade']
```

---

## Live evaluation (when `ANTHROPIC_API_KEY` is set)

To run the full 30-question live evaluation against `claude-opus-4-8`:

```bash
export ANTHROPIC_API_KEY="your-key-here"
.venv/bin/python eval/run_eval.py --judge
```

This writes per-question traces and verdicts to
`runs/eval_<timestamp>/results.jsonl` and a category accuracy table to
`runs/eval_<timestamp>/report.md`.
