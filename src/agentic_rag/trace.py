"""Per-run trace artifacts: runs/<timestamp>_<slug>/{trace.jsonl,result.json,result.md}."""

import json
import re
from datetime import datetime
from pathlib import Path

from .agent import RagResult


def _slug(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len] or "run"


def write_trace(result: RagResult, runs_dir: Path) -> Path:
    run_dir = runs_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{_slug(result.question)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "trace.jsonl", "w") as f:
        for step in result.steps:
            f.write(json.dumps(step) + "\n")

    (run_dir / "result.json").write_text(json.dumps(result.to_dict(), indent=2))

    lines = [f"# {result.question}", "",
             f"**Status:** {result.status}"
             + (f" · confidence {result.confidence:.2f}" if result.confidence is not None else ""),
             "", result.answer, ""]
    if result.citations:
        lines += ["## Citations", "", "| chunk | document | page | section |", "|---|---|---|---|"]
        lines += [f"| `{c.chunk_id}` | {c.doc_id} | {c.page} | {c.section} |"
                  for c in result.citations]
        lines.append("")
    if result.queries_tried:
        lines += ["## Queries tried", ""] + [f"- {q}" for q in result.queries_tried] + [""]
    (run_dir / "result.md").write_text("\n".join(lines))
    return run_dir
