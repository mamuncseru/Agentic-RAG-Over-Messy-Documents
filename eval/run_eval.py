"""Run the 30-question eval.

Offline (no API key needed):
    .venv/bin/python eval/run_eval.py --retrieval-only

Live (needs ANTHROPIC_API_KEY and an ingested index):
    .venv/bin/python eval/run_eval.py [--judge]
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from agentic_rag.config import Config
from agentic_rag.evaluation import load_questions, run_full_eval, run_retrieval_eval
from agentic_rag.index import HybridIndex
from agentic_rag.pipeline import load_agent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the 30-question eval set")
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--retrieval-only", action="store_true",
                        help="score only whether gold docs are retrieved (offline)")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--judge", action="store_true",
                        help="also grade answers with an LLM judge (live mode only)")
    args = parser.parse_args(argv)

    cfg = Config()
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    questions = load_questions(Path(args.questions))
    print(f"{len(questions)} questions loaded")

    if args.retrieval_only:
        index = HybridIndex.load(cfg.index_dir, cfg)
        stats = run_retrieval_eval(index, questions, args.top_k)
        index.close()
        print(json.dumps(stats, indent=2))
        return 0

    if cfg.api_key is None:
        raise SystemExit("ANTHROPIC_API_KEY is not set — use --retrieval-only for "
                         "the offline mode, or set a key for the full eval")
    agent = load_agent(cfg)
    out_dir = Path("runs") / f"eval_{datetime.now():%Y%m%d_%H%M%S}"
    judge = agent.llm if args.judge else None
    summary = run_full_eval(agent, questions, out_dir, judge_llm=judge)
    print(json.dumps(summary, indent=2))
    print(f"report: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
