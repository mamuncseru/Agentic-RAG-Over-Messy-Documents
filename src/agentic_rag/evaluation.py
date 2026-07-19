"""Eval harness for the 30-question set.

Two graders:
- heuristic (offline-capable): key-fact substring groups + citation-doc checks,
  refusal expectations for unanswerable questions
- optional LLM judge (live only): compares the answer to the gold answer

Plus a retrieval-only mode that scores the hybrid index without any LLM.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .agent import AgenticRAG, RagResult
from .llm import LLM


@dataclass
class EvalQuestion:
    id: str
    category: str
    question: str
    gold_answer: str
    key_facts: list[list[str]]      # AND of OR-groups, pre-normalized
    gold_doc_ids: list[str]
    expect_refusal: bool
    require_all_docs: bool = False


def load_questions(path: Path) -> list[EvalQuestion]:
    questions = [EvalQuestion(**json.loads(line))
                 for line in path.read_text().splitlines() if line.strip()]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in eval set")
    return questions


def normalize(text: str) -> str:
    return text.lower().replace(",", "").replace("$", "")


# --------------------------------------------------------------------------
# heuristic grading


@dataclass
class QuestionGrade:
    qid: str
    category: str
    status: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    judge_verdict: bool | None = None
    judge_reason: str | None = None


def grade_result(q: EvalQuestion, result: RagResult) -> QuestionGrade:
    failures: list[str] = []

    if q.expect_refusal:
        if result.status != "refused":
            failures.append(f"expected refusal, got status={result.status!r}")
        return QuestionGrade(q.id, q.category, result.status, not failures, failures)

    if result.status != "answered":
        failures.append(f"expected an answer, got status={result.status!r}")
        return QuestionGrade(q.id, q.category, result.status, False, failures)

    answer_norm = normalize(result.answer)
    for group in q.key_facts:
        if not any(normalize(alt) in answer_norm for alt in group):
            failures.append(f"missing key fact (any of {group})")

    cited_docs = {c.doc_id for c in result.citations}
    if not cited_docs:
        failures.append("no citations")
    elif q.require_all_docs:
        missing = set(q.gold_doc_ids) - cited_docs
        if missing:
            failures.append(f"citations missing required docs: {sorted(missing)}")
    elif not cited_docs & set(q.gold_doc_ids):
        failures.append(f"no citation from gold docs {q.gold_doc_ids} (cited {sorted(cited_docs)})")

    return QuestionGrade(q.id, q.category, result.status, not failures, failures)


# --------------------------------------------------------------------------
# optional LLM judge (live mode)


class JudgeVerdict(BaseModel):
    correct: bool
    reason: str


JUDGE_SYSTEM = """\
You are grading a document-QA system. Given a question, a gold reference answer,
and the system's answer, decide whether the system's answer is factually
consistent with the gold answer. Minor wording differences are fine; wrong or
missing core facts are not.
"""


def judge_answer(llm: LLM, q: EvalQuestion, result: RagResult) -> JudgeVerdict:
    return llm.structured(
        system=JUDGE_SYSTEM,
        user=(f"Question: {q.question}\nGold answer: {q.gold_answer}\n"
              f"System answer: {result.answer}"),
        schema=JudgeVerdict)


# --------------------------------------------------------------------------
# retrieval-only eval (no LLM required)


def run_retrieval_eval(index, questions: list[EvalQuestion], top_k: int = 6) -> dict:
    """Fraction of answerable questions whose top-k hits touch a gold document."""
    scored = [q for q in questions if not q.expect_refusal]
    misses: list[str] = []
    all_docs_misses: list[str] = []
    for q in scored:
        hit_docs = {h.chunk.doc_id for h in index.search(q.question, top_k)}
        if not hit_docs & set(q.gold_doc_ids):
            misses.append(q.id)
        if q.require_all_docs and set(q.gold_doc_ids) - hit_docs:
            all_docs_misses.append(q.id)
    n = len(scored)
    return {
        "questions": n,
        "top_k": top_k,
        "hit_rate": (n - len(misses)) / n if n else 0.0,
        "misses": misses,
        "multi_doc_full_coverage_misses": all_docs_misses,
    }


# --------------------------------------------------------------------------
# full eval (live agent)


def run_full_eval(agent: AgenticRAG, questions: list[EvalQuestion],
                  out_dir: Path, judge_llm: LLM | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    grades: list[QuestionGrade] = []
    with open(out_dir / "results.jsonl", "w") as f:
        for q in questions:
            result = agent.ask(q.question)
            grade = grade_result(q, result)
            if judge_llm is not None and result.status == "answered":
                verdict = judge_answer(judge_llm, q, result)
                grade.judge_verdict = verdict.correct
                grade.judge_reason = verdict.reason
            grades.append(grade)
            f.write(json.dumps({"question": q.id, "grade": grade.__dict__,
                                "result": result.to_dict()}) + "\n")
    summary = summarize(grades)
    (out_dir / "report.md").write_text(render_report(grades, summary))
    return summary


def summarize(grades: list[QuestionGrade]) -> dict:
    by_cat: dict[str, list[QuestionGrade]] = {}
    for g in grades:
        by_cat.setdefault(g.category, []).append(g)
    return {
        "total": len(grades),
        "passed": sum(g.passed for g in grades),
        "accuracy": (sum(g.passed for g in grades) / len(grades)) if grades else 0.0,
        "by_category": {cat: {"total": len(gs), "passed": sum(g.passed for g in gs)}
                        for cat, gs in sorted(by_cat.items())},
        "judged_correct": sum(1 for g in grades if g.judge_verdict) or None,
    }


def render_report(grades: list[QuestionGrade], summary: dict) -> str:
    lines = [f"# Eval report — {datetime.now():%Y-%m-%d %H:%M}", "",
             f"**{summary['passed']}/{summary['total']} passed "
             f"({summary['accuracy']:.0%})**", "", "| category | passed |", "|---|---|"]
    for cat, s in summary["by_category"].items():
        lines.append(f"| {cat} | {s['passed']}/{s['total']} |")
    lines += ["", "| q | category | status | pass | failures |", "|---|---|---|---|---|"]
    for g in grades:
        lines.append(f"| {g.qid} | {g.category} | {g.status} | "
                     f"{'✅' if g.passed else '❌'} | {'; '.join(g.failures) or '—'} |")
    return "\n".join(lines) + "\n"
