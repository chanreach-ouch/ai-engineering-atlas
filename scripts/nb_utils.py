"""Utilities for constructing and reading standard Jupyter notebooks cleanly."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

STANDARD_METADATA = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12",
        "mimetype": "text/x-python",
        "codemirror_mode": {"name": "ipython", "version": 3},
        "pygments_lexer": "ipython3",
        "nbconvert_exporter": "python",
        "file_extension": ".py",
    },
}


def md(text: str):
    """Create a Markdown cell with normalized line endings."""
    return new_markdown_cell(source=text.strip() + "\n")


def code(source: str):
    """Create a Code cell with normalized line endings."""
    return new_code_cell(source=source.strip() + "\n")


def save_notebook(path: Path, cells: Iterable[Tuple[str, str]], execute_ready: bool = True) -> Path:
    """Build and write a validated nbformat v4 notebook to disk."""
    nb_cells = []
    for cell_type, content in cells:
        if cell_type == "md":
            nb_cells.append(md(content))
        elif cell_type == "code":
            nb_cells.append(code(content))
        else:
            raise ValueError(f"Unsupported cell type: {cell_type}")

    nb = new_notebook(cells=nb_cells, metadata=dict(STANDARD_METADATA))
    nb["nbformat"] = 4
    nb["nbformat_minor"] = 5
    nbformat.validate(nb)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    return path
