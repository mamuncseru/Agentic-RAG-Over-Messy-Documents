"""Pipeline wiring, trace artifacts, and CLI behaviour — all offline."""

import json
import shutil

import pytest

from agentic_rag.agent import AgenticRAG, DraftAnswer, RelevanceGrade, RetrievalDecision
from agentic_rag.cli import main
from agentic_rag.config import Config
from agentic_rag.pipeline import answer_question, ingest, load_agent
from agentic_rag.llm import LLM

from fakes import ScriptedLLM


@pytest.fixture()
def data_dir(corpus_dir, tmp_path):
    d = tmp_path / "data"
    (d / "raw_pdfs").mkdir(parents=True)
    for pdf in corpus_dir.glob("*.pdf"):
        shutil.copy(pdf, d / "raw_pdfs" / pdf.name)
    return d


def test_ingest_builds_persistent_index(data_dir):
    cfg = Config(data_dir=data_dir, embedder="hash")
    stats = ingest(cfg)
    assert stats["documents"] == 4
    assert stats["chunks"] > 20
    assert stats["table_chunks"] >= 6
    assert stats["embedder"] == "hash"
    assert (cfg.index_dir / "meta.json").exists()

    agent = load_agent(cfg, client=object())  # client unused before .ask()
    assert isinstance(agent, AgenticRAG)
    hits = agent.index.search("lead service lines Alder Creek")
    assert hits
    agent.index.close()


def test_ingest_without_pdfs_exits(tmp_path):
    cfg = Config(data_dir=tmp_path / "empty")
    cfg.raw_pdf_dir.mkdir(parents=True)
    with pytest.raises(SystemExit):
        ingest(cfg)


def test_load_agent_without_index_exits(tmp_path):
    with pytest.raises(SystemExit):
        load_agent(Config(data_dir=tmp_path / "nothing"))


def test_answer_question_writes_trace(data_dir, tmp_path):
    cfg = Config(data_dir=data_dir, embedder="hash")
    ingest(cfg)
    agent = load_agent(cfg, client=object())
    agent.llm = ScriptedLLM([
        RetrievalDecision(action="retrieve", reason="corpus question"),
        RelevanceGrade(sufficient=True,
                       useful_chunk_ids=["northwind_energy_annual_report_2024#p1.t0"],
                       reason="found"),
        DraftAnswer(answerable=True,
                    answer="FY2024 generation revenue was $502.3M "
                           "[northwind_energy_annual_report_2024#p1.t0].",
                    cited_chunk_ids=["northwind_energy_annual_report_2024#p1.t0"],
                    confidence=0.95),
    ])
    runs = tmp_path / "runs"
    result, run_dir = answer_question(agent, "Northwind FY2024 generation revenue?", runs)
    agent.index.close()

    assert result.status == "answered"
    assert run_dir is not None and run_dir.parent == runs
    steps = [json.loads(l) for l in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert [s["step"] for s in steps] == [
        "retrieval_decision", "search", "relevance_grade", "draft_answer"]
    saved = json.loads((run_dir / "result.json").read_text())
    assert saved["status"] == "answered"
    md = (run_dir / "result.md").read_text()
    assert "502.3" in md and "## Citations" in md


def test_cli_ingest(data_dir, capsys):
    assert main(["--data-dir", str(data_dir), "ingest", "--embedder", "hash"]) == 0
    out = capsys.readouterr().out
    assert "Ingest complete" in out and "documents: 4" in out


def test_cli_ask_without_key_exits(data_dir, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        main(["--data-dir", str(data_dir), "ask", "anything"])


def test_llm_wrapper_accepts_injected_client():
    llm = LLM(Config(), client=object())
    assert llm.config.model == "claude-opus-4-8"
