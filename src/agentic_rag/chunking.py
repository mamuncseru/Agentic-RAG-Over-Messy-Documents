"""Assemble extracted elements into retrieval chunks.

Rules:
- a table is always its own chunk (atomic), prefixed with a context line so both
  BM25 and the embedder can match it to questions about the document
- prose is grouped under the nearest preceding heading and packed into chunks of
  at most ``max_chunk_chars`` with ``overlap_chars`` of trailing overlap
- chunk ids are stable and citable: ``{doc_id}#p{page}.{t|c}{n}``
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path

from .config import Config
from .extraction import Element, extract_elements


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    kind: str  # "text" | "table"
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def _looks_like_heading(text: str) -> bool:
    return (
        len(text) < 90
        and not text.endswith((".", ",", ";", "%", ")"))
        and not text.startswith(("|", "*"))
        and text[:1].isupper()
        and len(text.split()) <= 12
    )


@dataclass
class _Packer:
    doc_id: str
    max_chars: int
    overlap: int
    chunks: list[Chunk] = field(default_factory=list)
    buf: list[str] = field(default_factory=list)
    buf_page: int = 1
    section: str = ""
    counter: dict[str, int] = field(default_factory=dict)

    def _next_id(self, kind: str, page: int) -> str:
        key = f"p{page}.{'t' if kind == 'table' else 'c'}"
        n = self.counter.get(key, 0)
        self.counter[key] = n + 1
        return f"{self.doc_id}#{key}{n}"

    def flush(self):
        text = " ".join(self.buf).strip()
        if not text:
            self.buf = []
            return
        self.chunks.append(Chunk(
            chunk_id=self._next_id("text", self.buf_page),
            doc_id=self.doc_id, page=self.buf_page, kind="text",
            section=self.section, text=text,
        ))
        # keep a trailing overlap so facts split across boundaries stay findable
        tail = text[-self.overlap:]
        cut = tail.find(" ")
        self.buf = [tail[cut + 1:]] if 0 <= cut < len(tail) - 1 else []

    def add_text(self, el: Element):
        if not self.buf:
            self.buf_page = el.page
        self.buf.append(el.text)
        if sum(len(s) for s in self.buf) >= self.max_chars:
            self.flush()

    def add_table(self, el: Element):
        self.flush()
        self.buf = []
        context = f"[Table from {self.doc_id}, page {el.page}" + (f", section: {self.section}]" if self.section else "]")
        self.chunks.append(Chunk(
            chunk_id=self._next_id("table", el.page),
            doc_id=self.doc_id, page=el.page, kind="table",
            section=self.section, text=f"{context}\n{el.text}",
        ))

    def set_section(self, heading: str):
        self.flush()
        self.buf = []  # a new section starts clean, no overlap across headings
        self.section = heading


def chunk_document(pdf_path: Path, config: Config | None = None) -> list[Chunk]:
    config = config or Config()
    doc_id = pdf_path.stem
    packer = _Packer(doc_id=doc_id, max_chars=config.max_chunk_chars,
                     overlap=config.chunk_overlap_chars)
    for el in extract_elements(pdf_path):
        if el.kind == "table":
            packer.add_table(el)
        elif _looks_like_heading(el.text):
            packer.set_section(el.text)
        else:
            packer.add_text(el)
    packer.flush()
    return packer.chunks


def chunk_folder(pdf_dir: Path, config: Config | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        chunks.extend(chunk_document(pdf, config))
    return chunks
