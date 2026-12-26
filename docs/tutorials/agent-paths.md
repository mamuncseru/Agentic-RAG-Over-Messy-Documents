# 03 · Walking all three agent paths

`AgenticRAG` accepts any `LLM`-compatible object whose `.structured(...)`
method returns a validated Pydantic model. That makes it straightforward to
inspect every branch of the agent loop without an API key.

## 1. Run the built-in offline demo

```bash
.venv/bin/python examples/offline_demo.py
```

The script exercises all three main paths over the real hybrid index:

- **Q1 (happy path)**: `retrieval_decision` → `search` → `relevance_grade`
  (`sufficient=True`) → `draft_answer` → `status="answered"` with citation
  `northwind_energy_annual_report_2024#p1.t0`.
- **Q2 (rewrite path)**: first `relevance_grade` returns `sufficient=False`,
  `query_rewrite` expands `"old lead pipes"` to
  `"lead service line inventory replacement Alder Creek"`, second search and
  grade succeed, and the agent answers with
  `alder_creek_water_quality_2024#p1.c3`.
- **Q3 (refusal path)**: Northwind's revenue table starts at FY2022, so after
  the initial query plus 2 rewrites (`max_rewrites = 2`), the grader is still
  unsatisfied and `AgenticRAG.ask()` returns `status="refused"`.

## 2. Trigger hallucinated-citation rejection

Even if the grader says `sufficient=True` and the answering step returns
`answerable=True` with `confidence=0.95`, `AgenticRAG.ask()` intersects
`draft.cited_chunk_ids` with the chunk IDs actually passed into the prompt. If
no valid ID survives, the answer is refused:

```python
from pathlib import Path
from agentic_rag.agent import (
    AgenticRAG,
    DraftAnswer,
    RelevanceGrade,
    RetrievalDecision,
)
from agentic_rag.chunking import chunk_folder
from agentic_rag.config import Config
from agentic_rag.embeddings import HashingEmbedder
from agentic_rag.index import HybridIndex

chunks = chunk_folder(Path("data/raw_pdfs"))
index = HybridIndex.build(chunks, Config(), embedder=HashingEmbedder())


class OneShotLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def structured(self, *, system, user, schema, max_tokens=1200):
        return self.responses.pop(0)


agent = AgenticRAG(
    index,
    OneShotLLM([
        RetrievalDecision(action="retrieve", reason="factual question"),
        RelevanceGrade(
            sufficient=True,
            useful_chunk_ids=["northwind_energy_annual_report_2024#p1.t0"],
            reason="table found",
        ),
        DraftAnswer(
            answerable=True,
            answer="Revenue was $502.3M [fake_doc#p9.c0].",
            cited_chunk_ids=["fake_doc#p9.c0"],
            confidence=0.95,
        ),
    ]),
)

res = agent.ask("What was Northwind's Generation segment revenue in FY2024?")
print("status:", res.status)
print("answer:", res.answer)
print("citations:", res.citations)
index.close()
```

Output:

```text
status: refused
answer: I drafted an answer but couldn't ground it in any retrieved chunk, so I'm not returning it.
citations: []
```

The same guardrail also strips any mix of real and fabricated IDs so only
verified chunk IDs from the retrieved context appear in `res.citations`.
