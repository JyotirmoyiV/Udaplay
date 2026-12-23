"""Turn an AgentRun into a clear, cited report (markdown for notebooks)."""
from __future__ import annotations

import json


def format_report(run, include_steps: bool = False) -> str:
    a = run.answer
    parts = ["Local dataset"]
    if a.used_memory:
        parts.append("long-term memory")
    if a.used_web_search:
        parts.append("web search")
    tier = " + ".join(parts)
    lines = [f"### ❓ {run.question}"]
    if run.standalone and run.standalone != run.question:
        lines.append(f"*Interpreted as:* {run.standalone}")
    if include_steps:
        lines += ["", "**Steps**", ""]
        lines += [
            f"{i}. `{t['state']}`" + (f" · 🔧 `{t['tool']}`" if t["tool"] else "") + f" — {t['message']}"
            for i, t in enumerate(run.trace, 1)
        ]
    lines += ["", f"**Answer:** {a.answer}", ""]
    lines.append(f"**Confidence:** {a.confidence} &nbsp;|&nbsp; **Retrieval:** {tier}")
    lines.append(f"**State path:** {' → '.join(run.states)}")
    lines.append("")
    lines.append("**Sources:**")
    if a.sources:
        for s in a.sources:
            lines.append(f"- [{s}]({s})" if s.startswith("http") else f"- {s}")
    else:
        lines.append("- none (no supporting source found)")
    return "\n".join(lines)


def show_report(run, include_steps: bool = False) -> None:
    text = format_report(run, include_steps)
    try:
        from IPython.display import Markdown, display

        display(Markdown(text))
    except ImportError:
        print(text)


def show_json(run) -> None:
    print(json.dumps(run.to_dict(), indent=2, ensure_ascii=False))


def summary_table(runs: list) -> str:
    rows = ["| # | Question | State path | Web search | From memory | Confidence |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(runs, 1):
        rows.append(
            f"| {i} | {r.question} | {' → '.join(r.states)} | "
            f"{'yes' if r.answer.used_web_search else 'no'} | "
            f"{'yes' if r.answer.used_memory else 'no'} | {r.answer.confidence} |"
        )
    return "\n".join(rows)
