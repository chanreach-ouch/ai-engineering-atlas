"""Comprehensive quality assurance validator for notebooks and markdown links."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "curriculum_manifest.json"
REPORT_PATH = ROOT / "reports" / "VALIDATION_REPORT.json"

sys.path.insert(0, str(ROOT / "scripts"))
from check_progress import update_progress_artifacts  # noqa: E402

REQUIRED_SECTION_KEYWORDS = [
    "introduction",
    "intuitive explanation",
    "mathematical foundations",
    "algorithm walkthrough",
    "implementation from scratch",
    "professional implementation",
    "visualization",
    "model evaluation",
    "real-world application",
    "common mistakes",
    "exercises",
    "interview preparation",
    "summary",
    "references",
]

PLACEHOLDER_PATTERNS = [
    re.compile(r"\bTODO\b"),
    re.compile(r"\bFIXME\b"),
    re.compile(r"\bplaceholder\b", re.IGNORECASE),
]

LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _check_relative_links(text: str, source_dir: Path) -> List[str]:
    broken: List[str] = []
    for raw_target in LINK_PATTERN.findall(text):
        target = raw_target.strip().split("#")[0].split("?")[0]
        if not target or target.startswith(("http://", "https://", "mailto:", "file://", "#")):
            continue
        resolved = (source_dir / target).resolve()
        if not resolved.exists():
            broken.append(raw_target)
    return broken


def validate_notebook(
    nb_path: Path,
    kind: str = "lesson",
    execute: bool = False,
    timeout: int = 120,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    if "kernelspec" not in nb.metadata or "language_info" not in nb.metadata:
        warnings.append("Missing kernelspec or language_info metadata.")

    md_text_all = []
    code_cells = 0
    for idx, cell in enumerate(nb.cells):
        src = cell.source.strip()
        if not src:
            errors.append(f"Empty cell at index {idx}")
            continue

        if cell.cell_type == "markdown":
            md_text_all.append(src.lower())
            broken = _check_relative_links(src, nb_path.parent)
            for b in broken:
                errors.append(f"Broken relative link in cell {idx}: {b}")
            for pat in PLACEHOLDER_PATTERNS:
                if pat.search(src):
                    errors.append(f"Placeholder text '{pat.pattern}' in markdown cell {idx}")

        elif cell.cell_type == "code":
            code_cells += 1
            try:
                compile(src, f"{nb_path.name}#cell_{idx}", "exec")
            except SyntaxError as exc:
                errors.append(f"SyntaxError in cell {idx}: {exc}")

            is_exercise_cell = "# EXERCISE" in src or "YOUR CODE HERE" in src
            if not is_exercise_cell:
                for pat in PLACEHOLDER_PATTERNS:
                    if pat.search(src):
                        errors.append(f"Placeholder '{pat.pattern}' in code cell {idx}")

    if code_cells == 0:
        errors.append("Notebook contains zero code cells.")

    if kind == "lesson":
        joined_md = "\n".join(md_text_all)
        missing_sections = [s for s in REQUIRED_SECTION_KEYWORDS if s not in joined_md]
        if missing_sections:
            errors.append(f"Missing required sections: {missing_sections}")

    exec_status = "not_run"
    exec_seconds = 0.0
    if execute and not errors:
        t0 = time.perf_counter()
        try:
            client = NotebookClient(
                nb,
                timeout=timeout,
                kernel_name="python3",
                resources={"metadata": {"path": str(nb_path.parent)}},
            )
            client.execute()
            exec_status = "passed"
        except (CellExecutionError, TimeoutError, Exception) as exc:
            exec_status = "failed"
            errors.append(f"Execution error: {exc}")
        exec_seconds = round(time.perf_counter() - t0, 2)

    return {
        "file_path": nb_path.relative_to(ROOT).as_posix(),
        "valid_structure": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "execution_status": exec_status,
        "execution_seconds": exec_seconds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate curriculum notebooks.")
    parser.add_argument("--quick", action="store_true", help="Run structural, syntax, and link checks only.")
    parser.add_argument("--execute", action="store_true", help="Execute notebooks via nbclient.")
    parser.add_argument("--module", type=str, default=None, help="Filter by module folder prefix.")
    parser.add_argument("--timeout", type=int, default=120, help="Per-cell execution timeout in seconds.")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    results: List[Dict[str, Any]] = []
    any_error = False

    for entry in manifest["notebooks"]:
        if args.module and not entry["module"].startswith(args.module):
            continue
        nb_path = ROOT / entry["file_path"]
        if not nb_path.exists():
            continue

        res = validate_notebook(
            nb_path,
            kind=entry.get("kind", "lesson"),
            execute=args.execute and not args.quick,
            timeout=args.timeout,
        )
        results.append(res)
        if res["valid_structure"]:
            entry["implementation_status"] = "completed"
        if args.execute and not args.quick:
            entry["execution_status"] = res["execution_status"]
        if not res["valid_structure"]:
            any_error = True
            print(f"[FAIL] {res['file_path']}: {res['errors']}")
        else:
            tag = res["execution_status"] if args.execute else "structure_ok"
            print(f"[OK]   {res['file_path']} ({tag}, {res['execution_seconds']}s)")

    # Validate relative links in key root and module markdown files
    md_errors: List[Dict[str, str]] = []
    for md_file in list(ROOT.glob("*.md")) + list(ROOT.glob("*/*.md")):
        if ".venv" in md_file.parts:
            continue
        text = md_file.read_text(encoding="utf-8")
        for b in _check_relative_links(text, md_file.parent):
            md_errors.append({"file": md_file.relative_to(ROOT).as_posix(), "broken_link": b})
            any_error = True

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    coverage = update_progress_artifacts()

    report = {
        "checked_notebooks": len(results),
        "failed_notebooks": sum(1 for r in results if not r["valid_structure"]),
        "markdown_link_errors": md_errors,
        "coverage_summary": coverage,
        "results": results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Checked {len(results)} notebooks. Markdown link errors: {len(md_errors)}.")
    return 1 if any_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
