# Tutorials

Four hands-on walkthroughs covering every layer of the pipeline. Every snippet
runs offline on CPU with `.venv/bin/python` and requires no API key.

Make sure you have generated the sample PDFs first:

```bash
.venv/bin/python scripts/make_sample_pdfs.py
```

| # | Tutorial | What you'll do | Time |
| --- | --- | --- | --- |
| 01 | [Table-aware PDF extraction](table-extraction.md) | Inspect extracted elements, header/footer stripping, and atomic markdown table chunks | 10 min |
| 02 | [Hybrid BM25 + Qdrant search](hybrid-search.md) | Build an in-memory hybrid index and inspect dense rank, BM25 rank, and fused RRF scores | 10 min |
| 03 | [Walking all three agent paths](agent-paths.md) | Run happy, rewrite, and refusal paths offline and trigger hallucinated-citation rejection | 15 min |
| 04 | [Evaluating retrieval and grading](evaluation.md) | Score the 30-question eval set and test multi-doc citation grading | 10 min |
