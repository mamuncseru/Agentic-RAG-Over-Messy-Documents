"""Agent loop behaviour with a scripted LLM over a real hybrid index."""

import pytest

from agentic_rag.agent import (AgenticRAG, DraftAnswer, QueryRewrite,
                               RelevanceGrade, RetrievalDecision)
from agentic_rag.chunking import chunk_folder
from agentic_rag.config import Config
from agentic_rag.embeddings import HashingEmbedder
from agentic_rag.index import HybridIndex

from fakes import RecordingIndex, ScriptedLLM

QUESTION = "What was Northwind's generation segment revenue in FY2024?"
REV_TABLE = "northwind_energy_annual_report_2024#p1.t0"


@pytest.fixture(scope="module")
def real_index(corpus_dir):
    return HybridIndex.build(chunk_folder(corpus_dir), Config(), embedder=HashingEmbedder())


def make_agent(real_index, outputs, config=None):
    idx = RecordingIndex(real_index)
    llm = ScriptedLLM(outputs)
    return AgenticRAG(idx, llm, config or Config()), idx, llm


def retrieve_decision():
    return RetrievalDecision(action="retrieve", reason="corpus question")


def good_grade():
    return RelevanceGrade(sufficient=True, useful_chunk_ids=[REV_TABLE], reason="table found")


def good_answer(conf=0.9, cited=(REV_TABLE,)):
    return DraftAnswer(answerable=True,
                       answer=f"Generation revenue in FY2024 was $502.3M [{REV_TABLE}].",
                       cited_chunk_ids=list(cited), confidence=conf)


def test_direct_answer_skips_search(real_index):
    agent, idx, _ = make_agent(real_index, [
        RetrievalDecision(action="answer_directly", reason="greeting", direct_answer="Hello!")])
    result = agent.ask("hi there")
    assert result.status == "direct"
    assert result.answer == "Hello!"
    assert idx.queries == []


def test_decision_refusal(real_index):
    agent, idx, _ = make_agent(real_index, [
        RetrievalDecision(action="refuse", reason="asked to fabricate a document")])
    result = agent.ask("invent a page of the contract")
    assert result.status == "refused"
    assert idx.queries == []


def test_happy_path_answer_with_citations(real_index):
    agent, idx, llm = make_agent(real_index, [retrieve_decision(), good_grade(), good_answer()])
    result = agent.ask(QUESTION)
    assert result.status == "answered"
    assert "502.3" in result.answer
    assert [c.chunk_id for c in result.citations] == [REV_TABLE]
    assert result.citations[0].doc_id == "northwind_energy_annual_report_2024"
    assert result.citations[0].page == 1
    assert result.confidence == 0.9
    assert idx.queries == [QUESTION]
    assert [s["step"] for s in result.steps] == [
        "retrieval_decision", "search", "relevance_grade", "draft_answer"]


def test_rewrite_on_low_relevance(real_index):
    agent, idx, _ = make_agent(real_index, [
        retrieve_decision(),
        RelevanceGrade(sufficient=False, reason="no revenue figures in chunks"),
        QueryRewrite(rewritten_query="Northwind annual report revenue by segment table FY2024",
                     reason="name the table"),
        good_grade(),
        good_answer(),
    ])
    result = agent.ask(QUESTION)
    assert result.status == "answered"
    assert idx.queries == [QUESTION, "Northwind annual report revenue by segment table FY2024"]
    assert result.queries_tried == idx.queries
    assert any(s["step"] == "query_rewrite" for s in result.steps)


def test_refuses_when_never_sufficient(real_index):
    cfg = Config(max_rewrites=1)
    agent, idx, _ = make_agent(real_index, [
        retrieve_decision(),
        RelevanceGrade(sufficient=False, reason="nothing about 2021"),
        QueryRewrite(rewritten_query="Northwind 2021 revenue", reason="try year"),
        RelevanceGrade(sufficient=False, reason="corpus starts at FY2022"),
    ], cfg)
    result = agent.ask("What was Northwind's revenue in 2021?")
    assert result.status == "refused"
    assert len(idx.queries) == 2
    assert "couldn't find enough relevant material" in result.answer


def test_refuses_on_unanswerable_draft(real_index):
    agent, _, _ = make_agent(real_index, [
        retrieve_decision(), good_grade(),
        DraftAnswer(answerable=False, answer="The chunks lack 2021 figures.",
                    cited_chunk_ids=[], confidence=0.2)])
    result = agent.ask("What was Northwind's revenue in 2021?")
    assert result.status == "refused"
    assert "don't contain the answer" in result.answer


def test_refuses_on_low_confidence(real_index):
    agent, _, _ = make_agent(real_index, [
        retrieve_decision(), good_grade(), good_answer(conf=0.2)])
    result = agent.ask(QUESTION)
    assert result.status == "refused"
    assert "confidence" in result.answer
    assert result.confidence == 0.2


def test_hallucinated_citations_cause_refusal(real_index):
    agent, _, _ = make_agent(real_index, [
        retrieve_decision(), good_grade(),
        good_answer(cited=("made_up_doc#p9.c9",))])
    result = agent.ask(QUESTION)
    assert result.status == "refused"
    assert "ground" in result.answer


def test_invalid_citations_stripped_valid_kept(real_index):
    agent, _, _ = make_agent(real_index, [
        retrieve_decision(), good_grade(),
        good_answer(cited=(REV_TABLE, "made_up_doc#p9.c9"))])
    result = agent.ask(QUESTION)
    assert result.status == "answered"
    assert [c.chunk_id for c in result.citations] == [REV_TABLE]
