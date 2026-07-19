"""Table-aware PDF extraction built on PyMuPDF.

Produces a flat list of page elements per document:
- tables (via page.find_tables), rendered to markdown, kept atomic
- prose blocks with table regions excluded and margin headers/footers stripped
"""

from dataclasses import dataclass
from pathlib import Path

import fitz

# blocks whose bbox lies inside these bands are treated as repeating page furniture
HEADER_BAND = 58
FOOTER_BAND = 58


@dataclass
class Element:
    """One extracted unit from a page, in reading order."""

    kind: str  # "text" | "table"
    text: str
    page: int  # 1-based
    y0: float


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    def clean(cell: str | None) -> str:
        return " ".join((cell or "").split())

    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    lines = ["| " + " | ".join(clean(c) for c in header) + " |",
             "|" + "---|" * len(header)]
    for row in body:
        lines.append("| " + " | ".join(clean(c) for c in row) + " |")
    return "\n".join(lines)


def _rect_mostly_inside(inner: fitz.Rect, outer: fitz.Rect) -> bool:
    if inner.is_empty:
        return False
    overlap = fitz.Rect(inner) & outer
    return (overlap.get_area() / inner.get_area()) > 0.5 if not overlap.is_empty else False


def extract_elements(pdf_path: Path) -> list[Element]:
    """Extract tables and header/footer-stripped prose from one PDF, in order."""
    elements: list[Element] = []
    with fitz.open(pdf_path) as doc:
        for page_index, page in enumerate(doc):
            page_no = page_index + 1
            page_h = page.rect.height

            tables = page.find_tables().tables
            table_rects = [fitz.Rect(t.bbox) for t in tables]
            for t, rect in zip(tables, table_rects):
                md = _table_to_markdown(t.extract())
                if md:
                    elements.append(Element(kind="table", text=md, page=page_no, y0=rect.y0))

            for x0, y0, x1, y1, text, _bno, btype in page.get_text("blocks", sort=True):
                if btype != 0:  # skip image blocks
                    continue
                rect = fitz.Rect(x0, y0, x1, y1)
                if y1 < HEADER_BAND or y0 > page_h - FOOTER_BAND:
                    continue  # repeating header/footer furniture
                if any(_rect_mostly_inside(rect, tr) for tr in table_rects):
                    continue  # cell text already captured by the table
                cleaned = " ".join(text.split())
                if cleaned:
                    elements.append(Element(kind="text", text=cleaned, page=page_no, y0=y0))

    # reading order: page, then vertical position (tables interleave with prose)
    elements.sort(key=lambda e: (e.page, e.y0))
    return elements
