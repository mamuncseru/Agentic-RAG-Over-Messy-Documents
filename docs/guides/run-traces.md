# Inspecting run traces

Every call to `pipeline.answer_question()` (and `agentic-rag ask` unless
`--no-trace` is passed) writes a timestamped audit directory via
`trace.write_trace()`:

```text
runs/
  20260718_214512_what-was-northwind-s-generation-segment/
    trace.jsonl
    result.json
    result.md
```

## What each file contains

### `trace.jsonl`

One JSON object per line, in exact execution order. Every step logged by
`AgenticRAG.ask()` has a `"step"` key plus its structured payload:

| `step` value | Payload fields |
| --- | --- |
| `retrieval_decision` | `action`, `reason`, `direct_answer` |
| `search` | `attempt`, `query`, `hit_ids` |
| `relevance_grade` | `attempt`, `sufficient`, `useful_chunk_ids`, `reason` |
| `query_rewrite` | `rewritten_query`, `reason` |
| `draft_answer` | `answerable`, `answer`, `cited_chunk_ids`, `confidence` |

### `result.json`

The serialized `RagResult` dataclass (`status`, `question`, `answer`,
`citations`, `confidence`, `queries_tried`, `steps`). Each citation object
contains `chunk_id`, `doc_id`, `page`, and `section`.

### `result.md`

A human-readable report with the question as the heading, status and
confidence, the answer text, a markdown table of verified citations, and the
bulleted list of `queries_tried`.

## Writing traces from Python

```python
from pathlib import Path
from agentic_rag.pipeline import answer_question, load_agent

agent = load_agent()
result, run_dir = answer_question(
    agent,
    "What was Northwind's Generation revenue in FY2024?",
    runs_dir=Path("runs"),
)
print("Trace written to:", run_dir)
```

`runs/` is listed in `.gitignore`, so local traces are never accidentally
committed to the repository.
