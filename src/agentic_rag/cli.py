"""CLI: `agentic-rag ingest` and `agentic-rag ask "question"`."""

import argparse
import json
from pathlib import Path

from .config import Config
from .pipeline import answer_question, ingest, load_agent


def _config_from(args) -> Config:
    cfg = Config()
    if getattr(args, "data_dir", None):
        cfg.data_dir = Path(args.data_dir)
    if getattr(args, "embedder", None):
        cfg.embedder = args.embedder
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-rag",
                                     description="Agentic RAG over a folder of PDFs")
    parser.add_argument("--data-dir", help="override data directory (default: data)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="extract, chunk and index data/raw_pdfs")
    p_ingest.add_argument("--embedder", choices=["auto", "fastembed", "hash"],
                          help="embedding backend (default: auto)")

    p_ask = sub.add_parser("ask", help="answer a question over the indexed corpus")
    p_ask.add_argument("question")
    p_ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    p_ask.add_argument("--no-trace", action="store_true", help="skip writing a run trace")

    args = parser.parse_args(argv)
    cfg = _config_from(args)

    if args.command == "ingest":
        stats = ingest(cfg)
        print("Ingest complete:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        return 0

    # ask
    if cfg.api_key is None:
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set — live question answering needs it.\n"
            "The rest of the pipeline works offline: `pytest` for the test suite,\n"
            "`python examples/offline_demo.py` for a scripted end-to-end run.")
    agent = load_agent(cfg)
    runs_dir = None if args.no_trace else Path("runs")
    result, run_dir = answer_question(agent, args.question, runs_dir)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"[{result.status}]"
              + (f" (confidence {result.confidence:.2f})" if result.confidence is not None else ""))
        print(result.answer)
        if result.citations:
            print("\nSources:")
            for c in result.citations:
                print(f"  - {c.chunk_id}  ({c.doc_id}, p.{c.page}"
                      + (f", {c.section})" if c.section else ")"))
    if run_dir:
        print(f"\ntrace: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
