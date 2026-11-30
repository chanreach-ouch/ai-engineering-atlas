"""Environment, reproducibility, and path utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional

import numpy as np


def get_repo_root(start: Optional[Path] = None) -> Path:
    """Locate the repository root by searching upward for pyproject.toml or AGENTS.md."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists() or (candidate / "AGENTS.md").exists():
            return candidate
    return current


def set_seed(seed: int = 42) -> int:
    """Set reproducible random seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def get_device(prefer_gpu: bool = True) -> str:
    """Detect available compute device ('cuda' or 'cpu') safely."""
    if not prefer_gpu:
        return "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
