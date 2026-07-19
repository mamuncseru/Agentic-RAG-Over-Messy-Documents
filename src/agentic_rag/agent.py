"""The agentic RAG loop.

    question ─► retrieval decision ─► hybrid search ─► relevance grade
                     │                                     │ insufficient
                     │ direct / refuse                     ▼
                     ▼                          query rewrite (≤ max_rewrites)
                early exit                                 │
                                                           ▼
                                     answer with chunk-level citations
                                                           │ unanswerable /
                                                           │ low confidence /
                                                           │ no valid citation
                                                           ▼
                                                      refusal path

Each boxed step is one structured-output LLM call; every step is appended to
``RagResult.steps`` so runs are fully auditable.
"""

from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from .config import Config
from .index import HybridIndex, SearchHit
from .llm import LLM

# --------------------------------------------------------------------------
# structured-output schemas


class RetrievalDecision(BaseModel):
    action: Literal["retrieve", "answer_directly", "refuse"]
    reason: str
    direct_answer: str | None = None


class RelevanceGrade(BaseModel):
    sufficient: bool
    useful_chunk_ids: list[str] = Field(default_factory=list)
    reason: str


class QueryRewrite(BaseModel):
    rewritten_query: str
    reason: str


class DraftAnswer(BaseModel):
    answerable: bool
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


# --------------------------------------------------------------------------
# result types


@dataclass
class Citation:
    chunk_id: str
    doc_id: str
    page: int
    section: str


@dataclass
class RagResult:
    status: Literal["answered", "direct", "refused"]
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    confidence: float | None = None
    queries_tried: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# prompts

DECIDE_SYSTEM = """\
You are the routing step of a question-answering system over a private corpus of
PDF documents (corporate reports, water-quality reports, contract summaries).
Decide how to handle the user's message:
- "retrieve": the question plausibly concerns the document corpus and needs a
  search. This is the default for any factual question about organizations,
  numbers, dates, people, or terms that the corpus might cover.
- "answer_directly": greetings, small talk, questions about how this assistant
  works, or pure general-knowledge questions that clearly have nothing to do
  with a document corpus. Put your reply in direct_answer and note when an
  answer does not come from the documents.
- "refuse": requests you must not serve (harmful content, requests to fabricate
  document contents).
"""

GRADE_SYSTEM = """\
You are the relevance-grading step of a document QA system. Given a question and
retrieved chunks, decide whether the chunks are sufficient to answer.
- sufficient=true only if the specific fact(s) asked about appear in the chunks.
- List in useful_chunk_ids the ids of chunks actually containing relevant
  material (may be empty).
- Being on-topic is not enough: a chunk about the right document that lacks the
  asked-for fact does not make the set sufficient.
"""

REWRITE_SYSTEM = """\
You are the query-rewriting step of a document QA system. The previous search
query returned insufficient chunks. Write ONE better search query: expand
abbreviations, add likely synonyms and entity names, name the document type the
answer would live in, and prefer concrete terms from the question. Return only
the rewritten query and a short reason.
"""

ANSWER_SYSTEM = """\
You are the answering step of a document QA system. Answer the question using
ONLY the provided chunks.
- Cite evidence at the chunk level: after each claim, add its source marker in
  square brackets, e.g. [northwind_energy_annual_report_2024#p1.t0], and list
  every id you used in cited_chunk_ids.
- Quote numbers exactly as they appear in the chunks.
- If the chunks do not contain the answer, set answerable=false and say briefly
  what is missing — never guess or use outside knowledge.
- confidence is your honest estimate (0-1) that the answer is correct AND fully
  grounded in the cited chunks.
"""


def render_hits(hits: list[SearchHit]) -> str:
    parts = []
    for h in hits:
        c = h.chunk
        parts.append(f"[{c.chunk_id}] (doc: {c.doc_id}, page {c.page}"
                     + (f", section: {c.section})" if c.section else ")")
                     + f"\n{c.text}")
    return "\n---\n".join(parts)


# --------------------------------------------------------------------------
# the agent


class AgenticRAG:
    def __init__(self, index: HybridIndex, llm: LLM, config: Config | None = None):
        self.index = index
        self.llm = llm
        self.config = config or Config()

    # small helper so every step lands in the audit trail
    @staticmethod
    def _log(steps: list[dict], step: str, **payload) -> None:
        steps.append({"step": step, **payload})

    def ask(self, question: str) -> RagResult:
        cfg = self.config
        steps: list[dict] = []

        decision: RetrievalDecision = self.llm.structured(
            system=DECIDE_SYSTEM, user=question, schema=RetrievalDecision)
        self._log(steps, "retrieval_decision", **decision.model_dump())

        if decision.action == "answer_directly":
            return RagResult(status="direct", question=question,
                             answer=decision.direct_answer or decision.reason,
                             steps=steps)
        if decision.action == "refuse":
            return RagResult(status="refused", question=question,
                             answer=f"I can't help with that: {decision.reason}",
                             steps=steps)

        # retrieve → grade → (rewrite → retrieve → grade)*
        query = question
        queries_tried: list[str] = []
        hits: list[SearchHit] = []
        grade: RelevanceGrade | None = None
        for attempt in range(cfg.max_rewrites + 1):
            queries_tried.append(query)
            hits = self.index.search(query)
            self._log(steps, "search", attempt=attempt, query=query,
                      hit_ids=[h.chunk.chunk_id for h in hits])
            grade = self.llm.structured(
                system=GRADE_SYSTEM,
                user=f"Question: {question}\n\nRetrieved chunks:\n{render_hits(hits)}",
                schema=RelevanceGrade)
            self._log(steps, "relevance_grade", attempt=attempt, **grade.model_dump())
            if grade.sufficient:
                break
            if attempt < cfg.max_rewrites:
                rewrite: QueryRewrite = self.llm.structured(
                    system=REWRITE_SYSTEM,
                    user=(f"Question: {question}\nFailed query: {query}\n"
                          f"Why it failed: {grade.reason}"),
                    schema=QueryRewrite)
                self._log(steps, "query_rewrite", **rewrite.model_dump())
                query = rewrite.rewritten_query

        if grade is None or not grade.sufficient:
            return RagResult(
                status="refused", question=question,
                answer=("I couldn't find enough relevant material in the document "
                        f"corpus to answer this. Queries tried: {queries_tried}. "
                        f"Last grader note: {grade.reason if grade else 'n/a'}"),
                queries_tried=queries_tried, steps=steps)

        # answer over the chunks the grader found useful (fall back to all hits)
        useful = [h for h in hits if h.chunk.chunk_id in set(grade.useful_chunk_ids)] or hits
        draft: DraftAnswer = self.llm.structured(
            system=ANSWER_SYSTEM,
            user=f"Question: {question}\n\nChunks:\n{render_hits(useful)}",
            schema=DraftAnswer, max_tokens=cfg.max_answer_tokens)
        self._log(steps, "draft_answer", **draft.model_dump())

        if not draft.answerable:
            return RagResult(
                status="refused", question=question,
                answer=("The retrieved documents don't contain the answer. "
                        f"{draft.answer}"),
                queries_tried=queries_tried, steps=steps)

        # citation validation: only ids that were actually in the context count
        retrieved_ids = {h.chunk.chunk_id for h in useful}
        valid_ids = [cid for cid in dict.fromkeys(draft.cited_chunk_ids)
                     if cid in retrieved_ids]
        if not valid_ids:
            return RagResult(
                status="refused", question=question,
                answer=("I drafted an answer but couldn't ground it in any "
                        "retrieved chunk, so I'm not returning it."),
                queries_tried=queries_tried, steps=steps)
        if draft.confidence < cfg.min_confidence:
            return RagResult(
                status="refused", question=question,
                answer=("I found possibly relevant material but my confidence "
                        f"({draft.confidence:.2f}) is below the reporting "
                        f"threshold ({cfg.min_confidence}). "
                        "Rather than risk a wrong answer, I'm declining."),
                queries_tried=queries_tried, confidence=draft.confidence,
                steps=steps)

        citations = [Citation(chunk_id=cid, doc_id=self.index.by_id[cid].doc_id,
                              page=self.index.by_id[cid].page,
                              section=self.index.by_id[cid].section)
                     for cid in valid_ids]
        return RagResult(status="answered", question=question, answer=draft.answer,
                         citations=citations, confidence=draft.confidence,
                         queries_tried=queries_tried, steps=steps)
