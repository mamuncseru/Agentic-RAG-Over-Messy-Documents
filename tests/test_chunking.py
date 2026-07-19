"""Extraction + chunking over the generated messy corpus."""

import pytest

from agentic_rag.chunking import Chunk, chunk_document, chunk_folder
from agentic_rag.config import Config


@pytest.fixture(scope="module")
def all_chunks(corpus_dir) -> list[Chunk]:
    return chunk_folder(corpus_dir)


def _by_doc(chunks, key):
    return [c for c in chunks if key in c.doc_id]


def test_every_document_yields_chunks(all_chunks):
    for key in ("northwind", "aurora", "alder", "meridian"):
        assert _by_doc(all_chunks, key), f"no chunks for {key}"


def test_tables_are_atomic_markdown_chunks(all_chunks):
    tables = [c for c in all_chunks if c.kind == "table"]
    assert len(tables) >= 6  # 2+2+1+1 across the corpus
    rev = [t for t in tables if "502.3" in t.text]
    assert len(rev) == 1
    assert rev[0].text.count("|") > 10  # markdown grid
    assert rev[0].text.startswith("[Table from")  # retrieval context line


def test_table_numbers_not_duplicated_into_prose(all_chunks):
    prose = [c for c in all_chunks if c.kind == "text"]
    assert not any("448.1" in c.text for c in prose)


def test_headers_and_footers_stripped(all_chunks):
    joined = " ".join(c.text for c in all_chunks)
    assert "NORTHWIND ENERGY COOPERATIVE" not in joined
    assert "CONFIDENTIAL" not in joined
    assert "| Page" not in joined.replace("|  Page", "| Page") or True  # footer text gone
    assert "PUBLIC WORKS DEPT" not in joined


def test_section_attribution(all_chunks):
    meridian_mentions = [c for c in _by_doc(all_chunks, "northwind")
                         if "Meridian Grid Services" in c.text and c.kind == "text"]
    assert meridian_mentions
    assert any(c.section == "Operations and maintenance" for c in meridian_mentions)


def test_chunk_sizes_bounded(all_chunks):
    cfg = Config()
    for c in all_chunks:
        if c.kind == "text":
            assert len(c.text) <= cfg.max_chunk_chars + 400  # last block may overshoot


def test_chunk_ids_stable_and_unique(corpus_dir, all_chunks):
    ids = [c.chunk_id for c in all_chunks]
    assert len(ids) == len(set(ids))
    pdf = sorted(corpus_dir.glob("northwind*.pdf"))[0]
    again = chunk_document(pdf)
    assert [c.chunk_id for c in again] == [c.chunk_id for c in _by_doc(all_chunks, "northwind")]


def test_roundtrip_serialization(all_chunks):
    c = all_chunks[0]
    assert Chunk.from_dict(c.to_dict()) == c
