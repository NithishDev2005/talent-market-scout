from __future__ import annotations

import json
from pathlib import Path
import re
import uuid

from langgraph.types import Command
from src.graph import build_graph


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "run"


def run_cli():
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    raw_request = input(
        "Enter hiring request (e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'): "
    ).strip()
    result = graph.invoke({"raw_request": raw_request}, config=config)

    while "__interrupt__" in result and result["__interrupt__"]:
        payload = result["__interrupt__"][0].value
        questions = payload.get("questions", [])
        print("\n--- Agent paused: Clarification needed ---")
        answers = []
        for idx, q in enumerate(questions, start=1):
            print(f"{idx}. {q}")
            ans = input("   Your answer: ").strip()
            answers.append(ans)

        result = graph.invoke(Command(resume=answers), config=config)

    brief_json = result.get("market_brief", {})
    brief_md = result.get("markdown_brief", "")

    print("\n" + "=" * 60)
    print(brief_md)
    print("=" * 60)

    out_dir = Path("samples") / _slugify(raw_request)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(json.dumps(brief_json, indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(brief_md, encoding="utf-8")
    print(f"\nSaved JSON and Markdown brief to: {out_dir}")


if __name__ == "__main__":
    run_cli()