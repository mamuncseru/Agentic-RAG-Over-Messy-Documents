"""End-to-end demo that runs without an API key.

Real corpus, real table-aware chunking, real hybrid retrieval — only the LLM
steps are scripted, so you can watch all three paths of the agent loop:

    1. happy path      → answered, with chunk-level citations
    2. rewrite path    → first grade insufficient, query rewritten, answered
    3. refusal path    → grader never satisfied, agent declines

Run:  .venv/bin/python examples/offline_demo.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_sample_pdfs import generate  # noqa: E402

from agentic_rag.agent import (AgenticRAG, DraftAnswer, QueryRewrite,  # noqa: E402
                               RelevanceGrade, RetrievalDecision)
from agentic_rag.chunking import chunk_folder  # noqa: E402
from agentic_rag.config import Config  # noqa: E402
from agentic_rag.embeddings import HashingEmbedder  # noqa: E402
from agentic_rag.index import HybridIndex  # noqa: E402

REV_TABLE = "northwind_energy_annual_report_2024#p1.t0"
LEAD_CHUNK_DOC = "alder_creek_water_quality_2024"


class ScriptedLLM:
    """Stands in for the Anthropic client: returns queued step outputs."""

    def __init__(self, outputs):
        self.outputs = list(outputs)

    def structured(self, *, system, user, schema, max_tokens=1200):
        out = self.outputs.pop(0)
        assert isinstance(out, schema)
        return out


def show(result):
    print(f"  status     : {result.status}"
          + (f"  (confidence {result.confidence:.2f})" if result.confidence else ""))
    print(f"  answer     : {result.answer}")
    for c in result.citations:
        print(f"  cited      : {c.chunk_id}  ({c.doc_id}, p.{c.page})")
    if result.queries_tried:
        print(f"  queries    : {result.queries_tried}")
    print(f"  steps      : {[s['step'] for s in result.steps]}")
    print()


def main():
    pdf_dir = Path("data/raw_pdfs")
    if not any(pdf_dir.glob("*.pdf")):
        pdf_dir = Path(tempfile.mkdtemp()) / "pdfs"
        print(f"no corpus under data/raw_pdfs — generating into {pdf_dir}")
        generate(pdf_dir)

    print("chunking + indexing (BM25 + Qdrant :memory:, hashing embedder) …")
    chunks = chunk_folder(pdf_dir)
    index = HybridIndex.build(chunks, Config(), embedder=HashingEmbedder())
    print(f"  {len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents, "
          f"{sum(1 for c in chunks if c.kind == 'table')} table chunks\n")

    # 1 — happy path
    q1 = "What was Northwind's Generation segment revenue in FY2024?"
    print(f"Q1 (happy path): {q1}")
    agent = AgenticRAG(index, ScriptedLLM([
        RetrievalDecision(action="retrieve", reason="factual corpus question"),
        RelevanceGrade(sufficient=True, useful_chunk_ids=[REV_TABLE],
                       reason="revenue table retrieved"),
        DraftAnswer(answerable=True,
                    answer=f"Generation segment revenue in FY2024 was $502.3 million [{REV_TABLE}].",
                    cited_chunk_ids=[REV_TABLE], confidence=0.93),
    ]))
    show(agent.ask(q1))

    # 2 — rewrite path
    q2 = "How many old lead pipes are left in the Alder Creek system?"
    lead_chunk = next(c.chunk_id for c in chunks
                      if c.doc_id == LEAD_CHUNK_DOC and "112" in c.text)
    print(f"Q2 (rewrite path): {q2}")
    agent = AgenticRAG(index, ScriptedLLM([
        RetrievalDecision(action="retrieve", reason="factual corpus question"),
        RelevanceGrade(sufficient=False,
                       reason="chunks mention water quality but not pipe counts"),
        QueryRewrite(rewritten_query="lead service line inventory replacement Alder Creek",
                     reason="use the report's own terminology"),
        RelevanceGrade(sufficient=True, useful_chunk_ids=[lead_chunk],
                       reason="inventory paragraph retrieved"),
        DraftAnswer(answerable=True,
                    answer=f"112 lead service lines remain, to be replaced by the end of 2027 [{lead_chunk}].",
                    cited_chunk_ids=[lead_chunk], confidence=0.88),
    ]))
    show(agent.ask(q2))

    # 3 — refusal path
    q3 = "What was Northwind Energy's total revenue in FY2021?"
    print(f"Q3 (refusal path): {q3}")
    agent = AgenticRAG(index, ScriptedLLM([
        RetrievalDecision(action="retrieve", reason="factual corpus question"),
        RelevanceGrade(sufficient=False, reason="revenue table starts at FY2022"),
        QueryRewrite(rewritten_query="Northwind revenue 2021 annual report",
                     reason="try explicit year"),
        RelevanceGrade(sufficient=False, reason="still no FY2021 figures"),
        QueryRewrite(rewritten_query="Northwind historical revenue before 2022",
                     reason="broaden"),
        RelevanceGrade(sufficient=False, reason="corpus has no pre-2022 data"),
    ]))
    show(agent.ask(q3))

    index.close()
    print("done — the same loop runs live once ANTHROPIC_API_KEY is set "
          "(agentic-rag ask \"…\").")


if __name__ == "__main__":
    main()
