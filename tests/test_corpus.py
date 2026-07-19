"""The generated corpus must be reproducible and machine-readable."""

import sys
from pathlib import Path

import fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_sample_pdfs import generate  # noqa: E402


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> list[Path]:
    return generate(tmp_path_factory.mktemp("pdfs"))


def test_four_documents(corpus):
    assert len(corpus) == 4


def test_tables_are_detectable(corpus):
    """Every document must contain at least one table PyMuPDF can find."""
    for pdf in corpus:
        with fitz.open(pdf) as doc:
            n_tables = sum(len(page.find_tables().tables) for page in doc)
        assert n_tables >= 1, f"no detectable tables in {pdf.name}"


def test_key_facts_present(corpus):
    """Spot-check facts the eval set will grade against."""
    expectations = {
        "northwind": ["502.3", "Dana Whitfield", "Larkspur", "Meridian Grid Services"],
        "aurora": ["99.94%", "Helvetica Insurance Group", "Frankfurt", "214"],
        "water": ["41,300", "Miguel Ortega", "112", "0.003"],
        "meridian_msa": ["4,200", "Sofia Delgado", "90 days", "180,000"],
    }
    texts = {}
    for pdf in corpus:
        with fitz.open(pdf) as doc:
            texts[pdf.name] = "\n".join(page.get_text() for page in doc)
    for key, facts in expectations.items():
        matching = [t for name, t in texts.items() if key.split("_")[0] in name]
        assert matching, f"no corpus file matching {key}"
        for fact in facts:
            assert any(fact in t for t in matching), f"fact {fact!r} missing from {key}"


def test_headers_repeat_on_every_page(corpus):
    """The messy repeating header must actually repeat (extraction must strip it)."""
    with fitz.open([p for p in corpus if "northwind" in p.name][0]) as doc:
        assert doc.page_count >= 2
        for page in doc:
            assert "NORTHWIND ENERGY COOPERATIVE" in page.get_text()
