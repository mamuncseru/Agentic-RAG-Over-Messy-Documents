"""End-to-end wiring: ingest a PDF folder, load the agent, answer with traces."""

from pathlib import Path

from .agent import AgenticRAG, RagResult
from .chunking import chunk_folder
from .config import Config
from .index import HybridIndex
from .llm import LLM
from .trace import write_trace


def ingest(config: Config | None = None) -> dict:
    """Extract, chunk and index every PDF under config.raw_pdf_dir."""
    config = config or Config()
    chunks = chunk_folder(config.raw_pdf_dir, config)
    if not chunks:
        raise SystemExit(f"no PDFs found under {config.raw_pdf_dir} — "
                         "run scripts/make_sample_pdfs.py or drop your own PDFs there")
    index = HybridIndex.build(chunks, config, persist_dir=config.index_dir)
    stats = {
        "documents": len({c.doc_id for c in chunks}),
        "chunks": len(chunks),
        "table_chunks": sum(1 for c in chunks if c.kind == "table"),
        "embedder": index.embedder.name,
        "index_dir": str(config.index_dir),
    }
    index.close()
    return stats


def load_agent(config: Config | None = None, client=None) -> AgenticRAG:
    config = config or Config()
    if not (config.index_dir / "meta.json").exists():
        raise SystemExit(f"no index at {config.index_dir} — run `agentic-rag ingest` first")
    index = HybridIndex.load(config.index_dir, config)
    return AgenticRAG(index, LLM(config, client=client), config)


def answer_question(agent: AgenticRAG, question: str,
                    runs_dir: Path | None = None) -> tuple[RagResult, Path | None]:
    result = agent.ask(question)
    run_dir = write_trace(result, runs_dir) if runs_dir is not None else None
    return result, run_dir
