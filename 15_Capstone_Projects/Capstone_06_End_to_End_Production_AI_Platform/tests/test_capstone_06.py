"""Unit tests for Capstone 06 End-to-End Production AI Platform."""

import sys
import tempfile
from pathlib import Path

import numpy as np

CAP_SRC = Path(__file__).resolve().parents[1] / "src"
REPO_SRC = Path(__file__).resolve().parents[3] / "src"
sys.path.insert(0, str(CAP_SRC))
sys.path.insert(0, str(REPO_SRC))

from platform_service import (
    compute_psi,
    enforce_data_contract,
    load_verified_model,
    score_json_model,
    train_and_export_json,
)

from course_utils.datasets import generate_credit_risk_dataset


def test_platform_export_verify_and_psi():
    df = generate_credit_risk_dataset(seed=42, n_rows=600)
    feats = ["age", "annual_income", "loan_amount", "credit_utilization", "debt_to_income"]
    enforce_data_contract(df, feats + ["defaulted"])
    X = df[feats].to_numpy(dtype=np.float64)
    y = df["defaulted"].to_numpy()
    with tempfile.TemporaryDirectory() as tmp:
        meta = train_and_export_json(X[:450], y[:450], X[450:], y[450:], Path(tmp) / "m.json")
        spec = load_verified_model(meta["path"], meta["sha256"])
        probs = score_json_model(spec, X[450:])
        assert probs.shape == (150,) and np.all((probs > 0) & (probs < 1))
    assert compute_psi(X[:450, 4], X[:450, 4] + 0.25) >= 0.25
