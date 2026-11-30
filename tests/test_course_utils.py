"""Tests for shared course_utils helpers and deterministic synthetic datasets."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from course_utils.datasets import (  # noqa: E402
    generate_business_eda_dataset,
    generate_credit_risk_dataset,
    generate_financial_timeseries_dataset,
    generate_fraud_transactions_dataset,
)
from course_utils.env import get_device, get_repo_root, set_seed  # noqa: E402


def test_repo_root_found():
    root = get_repo_root(Path(__file__))
    assert (root / "pyproject.toml").exists()


def test_seed_and_device():
    assert set_seed(42) == 42
    assert get_device(prefer_gpu=False) == "cpu"
    assert get_device(prefer_gpu=True) in {"cpu", "cuda"}


def test_synthetic_datasets_shapes_and_reproducibility():
    df1 = generate_credit_risk_dataset(seed=42, n_rows=200)
    df2 = generate_credit_risk_dataset(seed=42, n_rows=200)
    assert df1.equals(df2)
    assert len(df1) == 200
    assert set(["age", "annual_income", "defaulted"]).issubset(df1.columns)

    eda = generate_business_eda_dataset(seed=42, n_rows=100)
    assert len(eda) == 100
    assert eda.isna().sum().sum() > 0  # intentionally includes missing values for Module 03

    ts = generate_financial_timeseries_dataset(seed=42, n_months=60)
    assert len(ts) == 60
    assert (ts["profit_usd"] - (ts["revenue_usd"] - ts["expense_usd"])).abs().max() < 1e-6

    fraud = generate_fraud_transactions_dataset(seed=42, n_rows=500)
    assert len(fraud) == 500
    assert 0.005 <= fraud["is_fraud"].mean() <= 0.10
