# 04 · Evaluating retrieval and grading

`eval/questions.jsonl` holds 30 graded questions over the sample corpus:
8 `table_lookup`, 12 `single_fact`, 4 `multi_doc`, and 6 `unanswerable`.

## 1. Run the offline retrieval eval

Against the persisted index in `data/index/`:

```bash
.venv/bin/python eval/run_eval.py --retrieval-only
```

```json
{
  "questions": 24,
  "top_k": 6,
  "hit_rate": 1.0,
  "misses": [],
  "multi_doc_full_coverage_misses": []
}
```

## 2. Inspect heuristic grading in Python

`grade_result()` checks normalized key facts (`normalize()` lowercases and
strips `,` and `$`), citation coverage, and refusal expectations. For
`multi_doc` questions (`require_all_docs=True`), citing only one of the two
gold documents fails the check even if both numbers appear in the answer:

```python
import json
from pathlib import Path
from agentic_rag.agent import Citation, RagResult
from agentic_rag.chunking import chunk_folder
from agentic_rag.config import Config
from agentic_rag.embeddings import HashingEmbedder
from agentic_rag.evaluation import grade_result, load_questions, run_retrieval_eval
from agentic_rag.index import HybridIndex

chunks = chunk_folder(Path("data/raw_pdfs"))
index = HybridIndex.build(chunks, Config(), embedder=HashingEmbedder())
qs = load_questions(Path("eval/questions.jsonl"))

stats = run_retrieval_eval(index, qs, top_k=6)
print("Retrieval eval (hash, top_k=6):", json.dumps(stats))

q22 = next(q for q in qs if q.id == "q22")
partial = RagResult(
    status="answered",
    question=q22.question,
    answer="Northwind had 1,284 employees and Aurora had 437.",
    citations=[
        Citation(
            "northwind_energy_annual_report_2024#p1.c0",
            "northwind_energy_annual_report_2024",
            1,
            "",
        )
    ],
    confidence=0.9,
)
g = grade_result(q22, partial)
print("Partial multi-doc grade:", g.passed, g.failures)
index.close()
```

Output:

```text
Retrieval eval (hash, top_k=6): {"questions": 24, "top_k": 6, "hit_rate": 1.0, "misses": [], "multi_doc_full_coverage_misses": []}
Partial multi-doc grade: False ["citations missing required docs: ['aurora_analytics_q3_2024_ops_review']"]
```

## 3. Run the full live eval (optional)

When `ANTHROPIC_API_KEY` is set, run all 30 questions through the live agent
and optionally add the `JudgeVerdict` LLM judge:

```bash
.venv/bin/python eval/run_eval.py --judge
```

This writes `runs/eval_<timestamp>/results.jsonl` and
`runs/eval_<timestamp>/report.md`.
