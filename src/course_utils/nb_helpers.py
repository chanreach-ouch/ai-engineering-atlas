"""Notebook construction helpers using nbformat v4.5."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def md(text: str):
    """Create a clean markdown cell."""
    return new_markdown_cell(text.strip() + "\n")


def code(source: str):
    """Create a clean code cell."""
    return new_code_cell(source.strip() + "\n")


def build_notebook(cells: Iterable) -> nbformat.NotebookNode:
    """Create a validated nbformat v4.5 notebook with standard Python 3 metadata."""
    nb = new_notebook(cells=list(cells))
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.12",
        "mimetype": "text/x-python",
        "codemirror_mode": {"name": "ipython", "version": 3},
        "pygments_lexer": "ipython3",
        "nbconvert_exporter": "python",
        "file_extension": ".py",
    }
    nbformat.validate(nb)
    return nb


def save_notebook(cells: List, path: Path) -> Path:
    """Validate and write a notebook to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook(cells)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    return path
