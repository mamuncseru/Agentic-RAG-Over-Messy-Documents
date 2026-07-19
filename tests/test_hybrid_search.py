"""Hybrid retrieval over the generated corpus, fully offline (hash embedder)."""

import pytest

from agentic_rag.chunking import chunk_folder
from agentic_rag.config import Config
from agentic_rag.embeddings import HashingEmbedder
from agentic_rag.index import HybridIndex


@pytest.fixture(scope="module")
def index(corpus_dir):
    chunks = chunk_folder(corpus_dir)
    return HybridIndex.build(chunks, Config(), embedder=HashingEmbedder())


def _top_docs(hits, n=3):
    return [h.chunk.chunk_id for h in hits[:n]]


def test_revenue_question_finds_revenue_table(index):
    hits = index.search("What was Northwind's generation segment revenue in FY2024?")
    assert any("northwind" in cid and ".t" in cid for cid in _top_docs(hits))


def test_lead_service_lines_question(index):
    hits = index.search("How many lead service lines remain in the Alder Creek system?")
    top = _top_docs(hits)
    assert any("alder_creek" in cid for cid in top)
    assert any("112" in h.chunk.text for h in hits[:3])


def test_mttr_question_finds_incident_table(index):
    hits = index.search("What was the MTTR for Sev-2 incidents at Aurora in Q3 2024?")
    assert any("aurora" in cid and ".t" in cid for cid in _top_docs(hits))


def test_fee_question_finds_fee_schedule(index):
    hits = index.search("How much does Meridian charge for a substation inspection visit?")
    assert any("4,200" in h.chunk.text for h in hits[:3])


def test_hits_carry_both_rankings(index):
    hits = index.search("Northwind revenue table 2024")
    assert any(h.dense_rank is not None and h.bm25_rank is not None for h in hits)


def test_rrf_scores_descending(index):
    hits = index.search("water quality")
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_persistence_roundtrip(corpus_dir, tmp_path):
    chunks = chunk_folder(corpus_dir)
    cfg = Config()
    built = HybridIndex.build(chunks, cfg, embedder=HashingEmbedder(),
                              persist_dir=tmp_path / "idx")
    q = "arbitration venue for Meridian disputes"
    expected = [h.chunk.chunk_id for h in built.search(q)]
    built.close()

    loaded = HybridIndex.load(tmp_path / "idx", cfg)
    assert loaded.embedder.name == "hash"
    assert [h.chunk.chunk_id for h in loaded.search(q)] == expected
    loaded.close()


def test_embedder_deterministic_and_normalized():
    e = HashingEmbedder()
    v1, v2 = e.embed(["substation inspection fee"]), e.embed(["substation inspection fee"])
    assert v1 == v2
    norm = sum(x * x for x in v1[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-9
    assert len(v1[0]) == e.dim
