# Agentic RAG over Messy Real Documents

Project #3 in the `my_ten_agentic_ai` series. An agentic RAG pipeline over a folder of
PDFs: table-aware extraction (PyMuPDF), hybrid search (BM25 + dense vectors in embedded
Qdrant, fused with RRF), a retrieval-decision step, query rewriting on low-relevance
results, answer generation with chunk-level citations, and a refusal path when
confidence is low. Ships with a 30-question eval set with graded answers.

Status and design: see [ROADMAP.md](ROADMAP.md). Full usage docs land in Phase 7.

## Quick start

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e . && .venv/bin/pip install pytest fastembed
.venv/bin/python scripts/make_sample_pdfs.py     # generate the messy sample corpus
.venv/bin/agentic-rag ingest                     # extract, chunk, index
.venv/bin/agentic-rag ask "..."                  # needs ANTHROPIC_API_KEY
.venv/bin/pytest                                 # offline, no key needed
```
