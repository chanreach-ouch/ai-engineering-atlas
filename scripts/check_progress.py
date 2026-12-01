"""Compute curriculum progress from configs/curriculum_manifest.json and update PROGRESS.md."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "curriculum_manifest.json"
PROGRESS_PATH = ROOT / "PROGRESS.md"
COVERAGE_PATH = ROOT / "reports" / "CURRICULUM_COVERAGE.json"


def compute_progress(sync_disk: bool = True) -> Dict[str, Any]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    notebooks: List[Dict[str, Any]] = data["notebooks"]

    by_module: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "completed": 0, "passed": 0, "smoke_passed": 0, "failed": 0, "hours": 0.0}
    )

    for nb in notebooks:
        nb_path = ROOT / nb["file_path"]
        if sync_disk and not nb_path.exists():
            nb["implementation_status"] = "pending"
            nb["execution_status"] = "not_run"

        mod = by_module[nb["module"]]
        mod["total"] += 1
        mod["hours"] += float(nb["estimated_hours"])
        if nb["implementation_status"] == "completed":
            mod["completed"] += 1
        if nb["execution_status"] == "passed":
            mod["passed"] += 1
        elif nb["execution_status"] == "smoke_passed":
            mod["smoke_passed"] += 1
        elif nb["execution_status"] == "failed":
            mod["failed"] += 1

    if sync_disk:
        MANIFEST_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    total = len(notebooks)
    completed = sum(m["completed"] for m in by_module.values())
    passed = sum(m["passed"] for m in by_module.values())
    smoke_passed = sum(m["smoke_passed"] for m in by_module.values())
    failed = sum(m["failed"] for m in by_module.values())

    summary = {
        "total_notebooks": total,
        "completed_notebooks": completed,
        "implementation_pct": round(100.0 * completed / total, 2) if total else 0.0,
        "validated_passed": passed,
        "validated_smoke_passed": smoke_passed,
        "validated_failed": failed,
        "execution_pct": round(100.0 * (passed + smoke_passed) / total, 2) if total else 0.0,
        "modules": dict(by_module),
    }

    COVERAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    COVERAGE_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_progress_md(notebooks, summary)
    return summary


def _write_progress_md(notebooks: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    lines = [
        "# Progress Tracker — AI Engineering: Zero to Advanced",
        "",
        f"- **Implemented Lessons**: {summary['completed_notebooks']} / {summary['total_notebooks']} ({summary['implementation_pct']}%)",
        f"- **Execution Validated**: {summary['validated_passed']} passed + {summary['validated_smoke_passed']} smoke-tested ({summary['execution_pct']}%)",
        "",
        "## Module Summary",
        "",
        "| Module | Implemented | Executed | Est. Hours |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for mod, stats in summary["modules"].items():
        exec_ok = stats["passed"] + stats["smoke_passed"]
        lines.append(f"| `{mod}` | {stats['completed']}/{stats['total']} | {exec_ok}/{stats['total']} | {stats['hours']:.1f}h |")

    current_mod = None
    for nb in notebooks:
        if nb["module"] != current_mod:
            current_mod = nb["module"]
            lines.extend(["", f"### `{current_mod}`", ""])
        mark = "x" if nb["implementation_status"] == "completed" else " "
        req_tag = "Required" if nb["required"] else "Optional"
        lines.append(
            f"- [{mark}] **{nb['notebook_id']}**: [{nb['title']}]({nb['file_path']}) "
            f"(`{nb['difficulty']}`, `{req_tag}`, `{nb['estimated_hours']}h`, exec: `{nb['execution_status']}`)"
        )

    PROGRESS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    summary = compute_progress(sync_disk=True)
    print(
        f"Progress: {summary['completed_notebooks']}/{summary['total_notebooks']} implemented "
        f"({summary['implementation_pct']}%), "
        f"{summary['validated_passed']} passed + {summary['validated_smoke_passed']} smoke-tested."
    )


if __name__ == "__main__":
    main()
