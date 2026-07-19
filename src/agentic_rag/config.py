"""Central configuration, read from environment with sane defaults."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    model: str = field(default_factory=lambda: os.environ.get("AGENTIC_RAG_MODEL", "claude-opus-4-8"))
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("AGENTIC_RAG_DATA_DIR", "data")))
    embedder: str = field(default_factory=lambda: os.environ.get("AGENTIC_RAG_EMBEDDER", "auto"))

    # chunking
    max_chunk_chars: int = 1600
    chunk_overlap_chars: int = 200

    # retrieval
    top_k: int = 6
    bm25_candidates: int = 20
    dense_candidates: int = 20
    rrf_k: int = 60

    # agent behaviour
    max_rewrites: int = 2
    max_answer_tokens: int = 2000
    min_confidence: float = 0.4

    @property
    def raw_pdf_dir(self) -> Path:
        return self.data_dir / "raw_pdfs"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def api_key(self) -> str | None:
        return os.environ.get("ANTHROPIC_API_KEY") or None
