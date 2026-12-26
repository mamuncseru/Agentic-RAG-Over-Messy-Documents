# Concepts

This page explains the four technical building blocks of the pipeline and why
each one is shaped the way it is in `src/agentic_rag/`.

---

## 1. Table-aware PDF extraction and chunking

Plain `page.get_text()` flattens tables into disconnected cell lines and mixes
repeating page headers/footers into surrounding paragraphs. `extraction.py` and
`chunking.py` avoid both failure modes:

- **Margin furniture stripping**: text blocks whose bounding box lies inside
  the top or bottom 58-point band (`HEADER_BAND = 58`, `FOOTER_BAND = 58`) are
  dropped before chunking.
- **Ruled table detection**: `page.find_tables()` locates each table's bounding
  box and extracts its cell matrix. `_table_to_markdown()` renders the matrix
  as a GitHub-flavored markdown table.
- **Deduplication**: prose blocks from `page.get_text("blocks", sort=True)`
  whose area overlaps a detected table bounding box by more than 50%
  (`_rect_mostly_inside`) are skipped so table text is never duplicated in prose
  chunks.
- **Atomic table chunks**: tables are never split. Each table flushes any
  buffered prose and becomes its own `Chunk(kind="table")` prefixed with a
  context header:
  ```text
  [Table from northwind_energy_annual_report_2024, page 1, section: Financial performance]
  ```
  That prefix gives both BM25 and the dense embedder the document name, page,
  and section heading alongside the table cells.
- **Section-aware prose packing**: headings (detected by `_looks_like_heading`)
  flush the buffer cleanly with **no overlap across section boundaries**. Within
  a section, prose blocks are packed up to `max_chunk_chars = 1600` with
  `chunk_overlap_chars = 200` of word-aligned trailing overlap.
- **Stable citable IDs**: every chunk receives a deterministic ID of the form
  `{doc_id}#p{page}.{t|c}{n}` (for example,
  `northwind_energy_annual_report_2024#p1.t0` for the first table on page 1, or
  `alder_creek_water_quality_2024#p1.c3` for the fourth prose chunk on page 1).

---

## 2. Hybrid search with Reciprocal Rank Fusion

Neither dense vectors nor keyword search alone is reliable across messy
documents: exact numbers, SKUs, and acronyms (`MTTR`, `MCL`, `502.3`, `Sev-2`)
favor BM25, while paraphrased questions (`"old lead pipes"` vs. `"lead service
line inventory"`) favor dense embeddings.

`HybridIndex` (`index.py`) runs both over the same chunk store:

1. **Dense leg**: embedded Qdrant (`QdrantClient(path=...)` or `:memory:`)
   stores cosine-normalized vectors from `Embedder` (`FastEmbedEmbedder` with
   `BAAI/bge-small-en-v1.5`, or `HashingEmbedder` as an offline 384-dim
   word/char-3gram fallback). Fetches up to `dense_candidates = 20` hits.
2. **Sparse leg**: `BM25Okapi` over `tokenize(chunk.text)` — a shared regex
   tokenizer `[a-z]+|\d+(?:\.\d+)?` that keeps decimal numbers like `502.3` and
   `0.003` intact. Fetches up to `bm25_candidates = 20` positive-scoring hits.
3. **Reciprocal Rank Fusion (RRF)**: each candidate chunk receives a fused score
   from its 0-indexed ranks in the dense and sparse lists:

$$\text{RRF}(c) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(c) + 1}, \quad k = 60$$

Chunks are sorted by fused score and truncated to `top_k = 6`, with each
`SearchHit` recording both `dense_rank` and `bm25_rank` for inspection.

---

## 3. Structured agentic loop

Rather than a single retrieve-and-generate prompt, `AgenticRAG.ask()`
(`agent.py`) breaks the decision into four Pydantic-validated steps, each
called through `LLM.structured()` (`client.messages.parse` with
`thinking={"type": "adaptive"}`):

| Step | Pydantic schema | Key fields |
| --- | --- | --- |
| 1. Route | `RetrievalDecision` | `action: "retrieve" | "answer_directly" | "refuse"`, `reason`, `direct_answer` |
| 2. Grade | `RelevanceGrade` | `sufficient: bool`, `useful_chunk_ids: list[str]`, `reason` |
| 3. Rewrite | `QueryRewrite` | `rewritten_query: str`, `reason` (triggered up to `max_rewrites = 2` times) |
| 4. Answer | `DraftAnswer` | `answerable: bool`, `answer: str`, `cited_chunk_ids: list[str]`, `confidence: float` |

The grading prompt explicitly enforces *"on-topic is not enough"*: a chunk from
the right document that lacks the specific asked-for fact must be marked
`sufficient=False`, triggering a query rewrite. When the grader succeeds, only
the chunks listed in `useful_chunk_ids` (falling back to all `hits` if empty)
are passed to the answering step.

---

## 4. Five refusal paths and citation validation

An agentic RAG system is judged as much by when it refuses as by when it
answers. `AgenticRAG.ask()` enforces five distinct refusal conditions:

1. **Upfront policy refusal**: `RetrievalDecision.action == "refuse"` (for
   example, requests to fabricate document contents).
2. **Grader exhaustion**: after the initial query plus `max_rewrites = 2`
   rewrites (3 search rounds total), `grade.sufficient` is still `False`.
3. **Model declares unanswerable**: `DraftAnswer.answerable == False`.
4. **No valid citation**: `draft.cited_chunk_ids` is intersected with the exact
   set of chunk IDs passed into the answering context (`retrieved_ids`).
   Hallucinated or out-of-context IDs are stripped; if `valid_ids` is empty, the
   agent refuses rather than returning an uncited answer.
5. **Low confidence**: `draft.confidence < config.min_confidence` (default
   `0.4`).

Every refusal returns `RagResult(status="refused", ...)` with the full
`queries_tried` and `steps` audit trail intact.

---

## 5. Offline-capable evaluation

`evaluation.py` separates retrieval quality from end-to-end answer quality:

- **Self-consistency check**: `tests/test_eval.py` verifies that every key fact
  in `eval/questions.jsonl` literally appears in its gold PDFs after
  `normalize()` (lowercasing and stripping `,` and `$`).
- **Retrieval-only eval**: `run_retrieval_eval()` checks whether `top_k` hits
  contain a gold document for every answerable question, and tracks
  `multi_doc_full_coverage_misses` for multi-document questions.
- **Heuristic answer grading**: `grade_result()` checks that every key-fact
  OR-group matches the normalized answer, that citations touch a gold document
  (or *all* gold documents when `require_all_docs=True`), and that unanswerable
  questions produce `status == "refused"`.
- **Optional LLM judge**: in live mode (`--judge`), `judge_answer()` asks
  Claude for a `JudgeVerdict(correct, reason)` comparing the system answer
  against `gold_answer`.
