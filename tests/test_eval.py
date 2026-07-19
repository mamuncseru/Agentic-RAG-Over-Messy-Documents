"""Eval-set integrity, grading logic, and offline retrieval scoring."""

from pathlib import Path

import fitz
import pytest

from agentic_rag.agent import Citation, RagResult
from agentic_rag.chunking import chunk_folder
from agentic_rag.config import Config
from agentic_rag.embeddings import HashingEmbedder
from agentic_rag.evaluation import (grade_result, load_questions, normalize,
                                    run_retrieval_eval, summarize)
from agentic_rag.index import HybridIndex

QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


@pytest.fixture(scope="module")
def questions():
    return load_questions(QUESTIONS_PATH)


def test_thirty_questions_with_expected_mix(questions):
    assert len(questions) == 30
    counts = {}
    for q in questions:
        counts[q.category] = counts.get(q.category, 0) + 1
    assert counts == {"table_lookup": 8, "single_fact": 12,
                      "multi_doc": 4, "unanswerable": 6}
    assert all(q.require_all_docs for q in questions if q.category == "multi_doc")


def test_gold_docs_exist_and_facts_are_in_corpus(questions, corpus_dir):
    """Self-consistency: every key fact must literally appear in its gold docs."""
    doc_text = {}
    for pdf in corpus_dir.glob("*.pdf"):
        with fitz.open(pdf) as d:
            doc_text[pdf.stem] = normalize("\n".join(p.get_text() for p in d))
    for q in questions:
        for doc_id in q.gold_doc_ids:
            assert doc_id in doc_text, f"{q.id}: unknown gold doc {doc_id}"
        if q.expect_refusal:
            continue
        combined = " ".join(doc_text[d] for d in q.gold_doc_ids)
        for group in q.key_facts:
            assert any(normalize(alt) in combined for alt in group), \
                f"{q.id}: no alternative of {group} found in gold docs"


def _answered(answer, cited, conf=0.9):
    return RagResult(status="answered", question="?", answer=answer,
                     citations=[Citation(chunk_id=f"{d}#p1.c0", doc_id=d,
                                         page=1, section="") for d in cited],
                     confidence=conf)


def test_grading_happy_path(questions):
    q = next(q for q in questions if q.id == "q01")
    good = _answered("Generation revenue was $502.3M.",
                     ["northwind_energy_annual_report_2024"])
    assert grade_result(q, good).passed


def test_grading_catches_missing_fact(questions):
    q = next(q for q in questions if q.id == "q01")
    bad = _answered("Revenue went up nicely.", ["northwind_energy_annual_report_2024"])
    g = grade_result(q, bad)
    assert not g.passed and any("key fact" in f for f in g.failures)


def test_grading_catches_wrong_citation_doc(questions):
    q = next(q for q in questions if q.id == "q01")
    bad = _answered("Generation revenue was $502.3M.", ["meridian_msa_summary"])
    g = grade_result(q, bad)
    assert not g.passed and any("gold docs" in f for f in g.failures)


def test_grading_multi_doc_requires_all_docs(questions):
    q = next(q for q in questions if q.id == "q22")
    partial = _answered("Northwind had 1,284 employees; Aurora had 437.",
                        ["northwind_energy_annual_report_2024"])
    g = grade_result(q, partial)
    assert not g.passed and any("missing required docs" in f for f in g.failures)
    full = _answered("Northwind had 1,284 employees; Aurora had 437.",
                     ["northwind_energy_annual_report_2024",
                      "aurora_analytics_q3_2024_ops_review"])
    assert grade_result(q, full).passed


def test_grading_refusal_expectations(questions):
    q = next(q for q in questions if q.expect_refusal)
    refused = RagResult(status="refused", question="?", answer="not in corpus")
    assert grade_result(q, refused).passed
    answered = _answered("made something up", ["northwind_energy_annual_report_2024"])
    assert not grade_result(q, answered).passed


def test_normalize_handles_numbers():
    assert normalize("$1,284 and $2,800") == "1284 and 2800"


def test_offline_retrieval_hit_rate(questions, corpus_dir):
    """Even the hashing fallback embedder must put a gold doc in top-6 for ≥90%."""
    index = HybridIndex.build(chunk_folder(corpus_dir), Config(),
                              embedder=HashingEmbedder())
    stats = run_retrieval_eval(index, questions, top_k=6)
    assert stats["questions"] == 24
    assert stats["hit_rate"] >= 0.9, stats


def test_summarize_counts():
    from agentic_rag.evaluation import QuestionGrade
    grades = [QuestionGrade("a", "x", "answered", True),
              QuestionGrade("b", "x", "refused", False, ["boom"])]
    s = summarize(grades)
    assert s["total"] == 2 and s["passed"] == 1
    assert s["by_category"]["x"] == {"total": 2, "passed": 1}
