"""Validate notebook JSON schema, metadata, syntax, 14-section structure, links, and execution."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import nbformat

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "curriculum_manifest.json"
REPORT_PATH = ROOT / "reports" / "VALIDATION_REPORT.json"

REQUIRED_SECTIONS = [
    "section 1",
    "section 2",
    "section 3",
    "section 4",
    "section 5",
    "section 6",
    "section 7",
    "section 8",
    "section 9",
    "section 10",
    "section 11",
    "section 12",
    "section 13",
    "section 14",
]

PLACEHOLDER_PATTERNS = [
    re.compile(r"\bTODO\b"),
    re.compile(r"\bFIXME\b"),
    re.compile(r"\bPLACEHOLDER\b", re.IGNORECASE),
]

MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _check_relative_links(md_text: str, base_dir: Path) -> List[str]:
    broken: List[str] = []
    for target in MD_LINK_RE.findall(md_text):
        clean = target.split("#", 1)[0].strip()
        if not clean or clean.startswith(("http://", "https://", "mailto:", "#")):
            continue
        resolved = (base_dir / clean).resolve()
        if not resolved.exists():
            broken.append(target)
    return broken


_SUBPROCESS_RUNNER = """
import json, sys, nbformat
from IPython.core.interactiveshell import InteractiveShell

nb_path = sys.argv[1]
nb = nbformat.read(nb_path, as_version=4)
shell = InteractiveShell()
for idx, cell in enumerate(nb.cells):
    if cell.cell_type != "code" or not cell.source.strip():
        continue
    res = shell.run_cell(cell.source, store_history=False)
    if res.error_before_exec is not None:
        raise res.error_before_exec
    if res.error_in_exec is not None:
        raise res.error_in_exec
"""


def validate_single_notebook(
    nb_path: Path,
    kind: str = "lesson",
    execute: bool = False,
    timeout: int = 120,
    smoke_env: bool = False,
    use_nbclient: bool = False,
) -> Dict[str, Any]:
    nb_path = nb_path.resolve()
    result: Dict[str, Any] = {
        "file": str(nb_path.relative_to(ROOT)).replace("\\", "/"),
        "exists": nb_path.exists(),
        "schema_ok": False,
        "metadata_ok": False,
        "syntax_ok": False,
        "sections_ok": False,
        "no_empty_cells": False,
        "no_placeholders": False,
        "links_ok": False,
        "execution_status": "not_run",
        "execution_seconds": 0.0,
        "errors": [],
    }
    if not nb_path.exists():
        result["errors"].append("File does not exist.")
        return result

    try:
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)
        result["schema_ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"nbformat validation failed: {exc}")
        return result

    meta = nb.get("metadata", {})
    result["metadata_ok"] = bool(meta.get("kernelspec") and meta.get("language_info"))
    if not result["metadata_ok"]:
        result["errors"].append("Missing kernelspec or language_info metadata.")

    empty_cells = [i for i, c in enumerate(nb.cells) if not c.source.strip()]
    result["no_empty_cells"] = len(empty_cells) == 0
    if empty_cells:
        result["errors"].append(f"Empty cells at indices: {empty_cells}")

    # Compile code cells and check placeholders outside exercise starter cells
    syntax_errors: List[str] = []
    placeholder_hits: List[str] = []
    broken_links: List[str] = []
    all_md_lower_parts: List[str] = []
    in_exercises = False

    for idx, cell in enumerate(nb.cells):
        src = cell.source
        if cell.cell_type == "markdown":
            lower = src.lower()
            all_md_lower_parts.append(lower)
            if re.search(r"(?:^|\n)#{1,3}\s*(?:section\s*)?11\b", lower):
                in_exercises = True
            elif re.search(r"(?:^|\n)#{1,3}\s*(?:section\s*)?12\b", lower):
                in_exercises = False
            broken_links.extend(_check_relative_links(src, nb_path.parent))
            for pat in PLACEHOLDER_PATTERNS:
                if pat.search(src):
                    placeholder_hits.append(f"md[{idx}]:{pat.pattern}")
        elif cell.cell_type == "code":
            try:
                compile(src, f"{nb_path.name}:cell_{idx}", "exec")
            except SyntaxError as exc:
                syntax_errors.append(f"cell[{idx}] line {exc.lineno}: {exc.msg}")
            if not in_exercises:
                for pat in PLACEHOLDER_PATTERNS:
                    if pat.search(src):
                        placeholder_hits.append(f"code[{idx}]:{pat.pattern}")

    result["syntax_ok"] = len(syntax_errors) == 0
    if syntax_errors:
        result["errors"].extend(syntax_errors)

    result["no_placeholders"] = len(placeholder_hits) == 0
    if placeholder_hits:
        result["errors"].append(f"Placeholder markers found: {placeholder_hits}")

    result["links_ok"] = len(broken_links) == 0
    if broken_links:
        result["errors"].append(f"Broken relative links: {broken_links}")

    if kind == "lesson":
        combined_md = "\n".join(all_md_lower_parts)
        missing_sections = [
            f"section {i}"
            for i in range(1, 15)
            if not re.search(rf"(?:^|\n)#{{1,3}}\s*(?:section\s*)?{i}\b", combined_md)
        ]
        result["sections_ok"] = len(missing_sections) == 0
        if missing_sections:
            result["errors"].append(f"Missing sections: {missing_sections}")
    else:
        result["sections_ok"] = True

    if execute and result["schema_ok"] and result["syntax_ok"]:
        t0 = time.perf_counter()
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        if smoke_env:
            env["COURSE_SMOKE_TEST"] = "1"
        try:
            if use_nbclient:
                from nbclient import NotebookClient

                client = NotebookClient(
                    nb,
                    timeout=timeout,
                    kernel_name="python3",
                    resources={"metadata": {"path": str(nb_path.parent)}},
                )
                client.execute()
            else:
                proc = subprocess.run(
                    [sys.executable, "-c", _SUBPROCESS_RUNNER, str(nb_path)],
                    cwd=str(nb_path.parent),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if proc.returncode != 0:
                    err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-8:]
                    raise RuntimeError(" | ".join(err_tail))
            result["execution_status"] = "smoke_passed" if smoke_env else "passed"
        except Exception as exc:  # noqa: BLE001
            result["execution_status"] = "failed"
            result["errors"].append(f"Execution failed: {exc}")
        finally:
            result["execution_seconds"] = round(time.perf_counter() - t0, 2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate curriculum notebooks.")
    parser.add_argument("--quick", action="store_true", help="Static checks only (no execution).")
    parser.add_argument("--execute", action="store_true", help="Execute notebooks via nbclient.")
    parser.add_argument("--module", type=str, default=None, help="Filter by module directory name.")
    parser.add_argument("--timeout", type=int, default=120, help="Per-notebook execution timeout (s).")
    parser.add_argument("--smoke", action="store_true", help="Set COURSE_SMOKE_TEST=1 during execution.")
    parser.add_argument("--nbclient", action="store_true", help="Use nbclient ZMQ kernel instead of isolated IPython subprocess.")
    parser.add_argument(
        "--ignore-cross-module-links",
        action="store_true",
        help="Do not fail on relative links pointing to other modules not yet created.",
    )
    parser.add_argument(
        "--only-unpassed",
        action="store_true",
        help="Skip executing notebooks already marked passed/smoke_passed in manifest.",
    )
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest["notebooks"]
    if args.module:
        entries = [e for e in entries if e["module"] == args.module]

    results: List[Dict[str, Any]] = []
    passed_static = 0
    executed_ok = 0
    executed_fail = 0

    for entry in entries:
        nb_path = ROOT / entry["file_path"]
        if not nb_path.exists():
            continue
        should_exec = args.execute and not args.quick
        if should_exec and args.only_unpassed and entry.get("execution_status") in {"passed", "smoke_passed"}:
            should_exec = False
        res = validate_single_notebook(
            nb_path,
            kind=entry.get("kind", "lesson"),
            execute=should_exec,
            timeout=args.timeout,
            smoke_env=args.smoke,
            use_nbclient=args.nbclient,
        )
        if args.ignore_cross_module_links and not res["links_ok"]:
            remaining_errs = [e for e in res["errors"] if not e.startswith("Broken relative links:")]
            broken_list = [e for e in res["errors"] if e.startswith("Broken relative links:")]
            if broken_list and "../" in broken_list[0]:
                res["links_ok"] = True
                res["errors"] = remaining_errs

        res["notebook_id"] = entry["notebook_id"]
        results.append(res)
        static_ok_line = (
            res["schema_ok"]
            and res["metadata_ok"]
            and res["syntax_ok"]
            and res["sections_ok"]
            and res["no_empty_cells"]
            and res["no_placeholders"]
            and res["links_ok"]
        )
        print(f"  [{entry['notebook_id']}] static={static_ok_line} exec={res['execution_status']} ({res['execution_seconds']}s)", flush=True)

        static_ok = (
            res["schema_ok"]
            and res["metadata_ok"]
            and res["syntax_ok"]
            and res["sections_ok"]
            and res["no_empty_cells"]
            and res["no_placeholders"]
            and res["links_ok"]
        )
        if static_ok:
            passed_static += 1
            entry["implementation_status"] = "completed"
        if should_exec:
            entry["execution_status"] = res["execution_status"]
            if res["execution_status"] in {"passed", "smoke_passed"}:
                executed_ok += 1
            elif res["execution_status"] == "failed":
                executed_fail += 1
        elif args.execute and not args.quick and entry.get("execution_status") in {"passed", "smoke_passed"}:
            executed_ok += 1

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = {
        "checked_notebooks": len(results),
        "static_passed": passed_static,
        "executed_ok": executed_ok,
        "executed_fail": executed_fail,
        "results": results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Validated {len(results)} existing notebooks | "
        f"Static OK: {passed_static}/{len(results)} | "
        f"Exec OK: {executed_ok}, Failed: {executed_fail}"
    )
    if executed_fail > 0 or passed_static < len(results):
        for r in results:
            if r["errors"]:
                print(f"  [ERROR] {r['file']}: {r['errors']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
