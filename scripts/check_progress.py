"""Calculate curriculum progress and synchronize PROGRESS.md and reports/CURRICULUM_COVERAGE.json."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "curriculum_manifest.json"
PROGRESS_PATH = ROOT / "PROGRESS.md"
COVERAGE_PATH = ROOT / "reports" / "CURRICULUM_COVERAGE.json"


def update_progress_artifacts() -> Dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    notebooks: List[Dict[str, Any]] = manifest["notebooks"]

    by_module: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for nb in notebooks:
        nb_file = ROOT / nb["file_path"]
        if not nb_file.exists():
            nb["implementation_status"] = "pending"
        by_module[nb["module"]].append(nb)

    total = len(notebooks)
    implemented = sum(1 for n in notebooks if n["implementation_status"] == "completed")
    executed_passed = sum(
        1 for n in notebooks if n["execution_status"] in {"passed", "smoke_passed"}
    )
    required_total = sum(1 for n in notebooks if n["required"])
    required_impl = sum(
        1 for n in notebooks if n["required"] and n["implementation_status"] == "completed"
    )

    module_summary = {}
    lines = [
        "# Course Progress Tracker — AI Engineering: Zero to Advanced",
        "",
        f"- **Implemented Notebooks**: {implemented} / {total} ({100.0 * implemented / total:.1f}%)",
        f"- **Execution Validated**: {executed_passed} / {total} ({100.0 * executed_passed / total:.1f}%)",
        f"- **Required Lessons Implemented**: {required_impl} / {required_total}",
        "",
        "> Run `python scripts/check_progress.py` to refresh this file from `configs/curriculum_manifest.json`.",
        "",
    ]

    for mod_name, mod_nbs in by_module.items():
        mod_impl = sum(1 for n in mod_nbs if n["implementation_status"] == "completed")
        mod_exec = sum(1 for n in mod_nbs if n["execution_status"] in {"passed", "smoke_passed"})
        module_summary[mod_name] = {
            "total": len(mod_nbs),
            "implemented": mod_impl,
            "validated": mod_exec,
        }
        lines.append(f"## {mod_name} ({mod_impl}/{len(mod_nbs)} implemented, {mod_exec}/{len(mod_nbs)} validated)")
        lines.append("")
        for n in mod_nbs:
            box = "x" if n["implementation_status"] == "completed" else " "
            req_tag = "Required" if n["required"] else "Optional"
            exec_tag = n["execution_status"]
            lines.append(
                f"- [{box}] `{n['notebook_id']}` [{n['title']}]({n['file_path']}) "
                f"— *{n['difficulty']}*, {n['estimated_hours']}h, {req_tag}, exec: `{exec_tag}`"
            )
        lines.append("")

    PROGRESS_PATH.write_text("\n".join(lines), encoding="utf-8")

    coverage = {
        "total_notebooks": total,
        "implemented_notebooks": implemented,
        "implementation_pct": round(100.0 * implemented / total, 2) if total else 0.0,
        "validated_notebooks": executed_passed,
        "execution_validation_pct": round(100.0 * executed_passed / total, 2) if total else 0.0,
        "required_total": required_total,
        "required_implemented": required_impl,
        "modules": module_summary,
    }
    COVERAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    COVERAGE_PATH.write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return coverage


def main() -> None:
    cov = update_progress_artifacts()
    print(
        f"Progress: {cov['implemented_notebooks']}/{cov['total_notebooks']} implemented "
        f"({cov['implementation_pct']}%), {cov['validated_notebooks']} validated "
        f"({cov['execution_validation_pct']}%)."
    )


if __name__ == "__main__":
    main()
