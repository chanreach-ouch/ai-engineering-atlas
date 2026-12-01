"""Environment, reproducibility, and path utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Optional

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


def call_asgi(app: Any, method: str, path: str, payload: Optional[dict] = None) -> tuple[int, Any]:
    """Invoke an async-route FastAPI/ASGI app in-process without opening OS sockets."""
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = [(b"content-type", b"application/json")] if payload is not None else []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": headers,
        "server": ("testserver", 80),
    }
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    res: dict[str, Any] = {"status": 500, "chunks": []}

    async def send(msg: dict[str, Any]) -> None:
        if msg["type"] == "http.response.start":
            res["status"] = msg["status"]
        elif msg["type"] == "http.response.body":
            res["chunks"].append(msg.get("body", b""))

    coro = app(scope, receive, send)
    try:
        while True:
            coro.send(None)
    except StopIteration:
        pass
    raw = b"".join(res["chunks"]).decode("utf-8")
    return int(res["status"]), (json.loads(raw) if raw else None)
