# Running live with Claude

The agent layer calls the raw Anthropic Python SDK directly (`anthropic>=0.40`)
via `client.messages.parse` with Pydantic `output_format` and
`thinking={"type": "adaptive"}`.

## Configuration

Copy `.env.example` or export the environment variables directly:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."

# Optional overrides (defaults shown):
export AGENTIC_RAG_MODEL="claude-opus-4-8"
export AGENTIC_RAG_DATA_DIR="data"
export AGENTIC_RAG_EMBEDDER="auto"   # auto | fastembed | hash
```

If `ANTHROPIC_API_KEY` is unset, `agentic-rag ask` and `eval/run_eval.py`
(without `--retrieval-only`) exit immediately with a clear message instead of
failing mid-pipeline.

## Asking questions from the CLI

```bash
.venv/bin/agentic-rag ask "What was Northwind's Generation revenue in FY2024?"
```

Useful options:

```bash
# Machine-readable JSON output
.venv/bin/agentic-rag ask "What was Northwind's net income for 2024?" --json

# Skip writing a trace folder under runs/
.venv/bin/agentic-rag ask "Hello!" --no-trace

# Query a custom data directory
.venv/bin/agentic-rag --data-dir /path/to/my_docs ask "Summarize the fee schedule"
```

## Running the 30-question live eval

```bash
# Heuristic grading only (key facts + citation docs + refusals)
.venv/bin/python eval/run_eval.py

# Heuristic grading + LLM judge (JudgeVerdict against gold_answer)
.venv/bin/python eval/run_eval.py --judge
```

Each live eval writes `runs/eval_<YYYYMMDD_HHMMSS>/results.jsonl` and
`runs/eval_<YYYYMMDD_HHMMSS>/report.md`.

## Budget and call counts

Per question, `AgenticRAG.ask()` makes:

- **1 call** on direct-answer or upfront-refusal paths (`RetrievalDecision`).
- **3 calls** on a clean happy path (`RetrievalDecision` → `RelevanceGrade` →
  `DraftAnswer`).
- **Up to 6 calls** when both rewrites are used before answering, or **6 calls**
  when both rewrites are exhausted and the agent refuses.
