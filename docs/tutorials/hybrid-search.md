# 02 · Hybrid BM25 + Qdrant search

`HybridIndex` runs two retrieval legs over the same chunks:

- **Dense**: cosine search in embedded Qdrant (`FastEmbedEmbedder` by default,
  or `HashingEmbedder` offline).
- **Sparse**: `BM25Okapi` over `tokenize(text)`, which keeps decimal numbers
  such as `502.3` and `0.003` intact.

Both rankings are combined with Reciprocal Rank Fusion (`rrf_k = 60`).

## Build an in-memory index and inspect ranks

```python
from pathlib import Path
from agentic_rag.chunking import chunk_folder
from agentic_rag.config import Config
from agentic_rag.embeddings import HashingEmbedder
from agentic_rag.index import HybridIndex

all_chunks = chunk_folder(Path("data/raw_pdfs"))
index = HybridIndex.build(all_chunks, Config(), embedder=HashingEmbedder())

for query in [
    "What was Northwind's Generation segment revenue in FY2024?",
    "How much does a thermal imaging survey cost?",
]:
    print(f"\nQuery: {query}")
    for hit in index.search(query, top_k=3):
        print(
            f"  score={hit.score:.4f}  dense={hit.dense_rank}  bm25={hit.bm25_rank}"
            f"  {hit.chunk.chunk_id} ({hit.chunk.kind})"
        )

index.close()
```

Output:

```text
Query: What was Northwind's Generation segment revenue in FY2024?
  score=0.0328  dense=0  bm25=0  northwind_energy_annual_report_2024#p1.t0 (table)
  score=0.0318  dense=3  bm25=1  northwind_energy_annual_report_2024#p1.c1 (text)
  score=0.0317  dense=2  bm25=2  northwind_energy_annual_report_2024#p1.t1 (table)

Query: How much does a thermal imaging survey cost?
  score=0.0323  dense=0  bm25=2  aurora_analytics_q3_2024_ops_review#p1.c4 (text)
  score=0.0323  dense=2  bm25=0  meridian_msa_summary#p1.t0 (table)
  score=0.0311  dense=6  bm25=1  northwind_energy_annual_report_2024#p1.c3 (text)
```

## Reading the output

- On the first query, both dense and BM25 rank the revenue table `#p1.t0` at
  rank `0`, producing the maximum two-leg RRF score:
  `1/(60+1) + 1/(60+1) = 0.0328`.
- On the second query, the hashing dense leg ranks an Aurora chunk first
  (`dense=0`), while BM25 puts the Meridian fee schedule table `#p1.t0` at
  `bm25=0`. RRF keeps `#p1.t0` at the top of the candidate set so the
  relevance grader receives the exact table containing `$2,800 per site`.

To persist the index to disk instead of `:memory:`, pass `persist_dir=Path("data/index")`
to `HybridIndex.build()` (which is what `agentic-rag ingest` does), and reload
later with `HybridIndex.load(Path("data/index"))`.
