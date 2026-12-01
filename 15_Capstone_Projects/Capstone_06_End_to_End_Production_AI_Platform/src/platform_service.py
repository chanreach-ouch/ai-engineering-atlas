"""Unified MLOps pipeline: SQL ingestion, SHA-256 JSON registry, behavioral gates & PSI monitor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def enforce_data_contract(df: pd.DataFrame, cols: list[str]) -> None:
    """Validate non-null schema and credit utilization bounds before training."""
    assert df[cols].notna().all().all(), "Null values found in required columns"
    assert (df["credit_utilization"].between(0.0, 2.0)).all(), "Out-of-range credit_utilization"


def train_and_export_json(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, out_path: Path) -> dict:
    """Train standardized logistic classifier, evaluate test AUC, and save checksummed JSON weights."""
    pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(random_state=42))]).fit(X_tr, y_tr)
    auc = float(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1]))
    payload = {
        "version": "1.0.0",
        "test_auc": round(auc, 4),
        "means": pipe.named_steps["sc"].mean_.tolist(),
        "scales": pipe.named_steps["sc"].scale_.tolist(),
        "coef": pipe.named_steps["clf"].coef_[0].tolist(),
        "intercept": float(pipe.named_steps["clf"].intercept_[0]),
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    out_path.write_bytes(raw)
    return {"path": out_path, "sha256": hashlib.sha256(raw).hexdigest(), "test_auc": payload["test_auc"]}


def load_verified_model(model_path: Path, expected_sha: str) -> dict:
    """Load JSON artifact strictly verifying SHA-256 digest."""
    raw = model_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise RuntimeError("Artifact SHA-256 checksum mismatch!")
    return json.loads(raw.decode("utf-8"))


def score_json_model(spec: dict, X: np.ndarray) -> np.ndarray:
    """Vectorized sigmoid inference from pure JSON weights."""
    z = (X - np.asarray(spec["means"])) / np.asarray(spec["scales"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(spec["coef"]) + spec["intercept"])))


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 8) -> float:
    """Compute Population Stability Index between baseline and production feature samples."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    qh = np.clip(np.histogram(ref, bins=edges)[0] / len(ref), 1e-6, None)
    ph = np.clip(np.histogram(cur, bins=edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((ph - qh) * np.log(ph / qh)))
