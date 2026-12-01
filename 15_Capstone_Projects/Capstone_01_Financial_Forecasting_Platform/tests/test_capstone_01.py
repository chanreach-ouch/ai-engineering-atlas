"""Unit tests for Capstone 01 Financial Forecasting Platform."""

import sys
from pathlib import Path

import numpy as np

CAP_SRC = Path(__file__).resolve().parents[1] / "src"
REPO_SRC = Path(__file__).resolve().parents[3] / "src"
sys.path.insert(0, str(CAP_SRC))
sys.path.insert(0, str(REPO_SRC))

from forecaster import (
    build_causal_lags,
    split_conformal_interval,
    stress_test_cashflow,
    walk_forward_ridge,
)

from course_utils.datasets import generate_financial_timeseries_dataset


def test_walk_forward_beats_seasonal_naive():
    df = generate_financial_timeseries_dataset(seed=42, n_months=120)
    rev = df["revenue_usd"].to_numpy()
    res = walk_forward_ridge(rev, min_train=60)
    rmse_ridge = float(np.sqrt(np.mean((res["actual"] - res["ridge"]) ** 2)))
    rmse_snaive = float(np.sqrt(np.mean((res["actual"] - res["snaive"]) ** 2)))
    assert rmse_ridge < rmse_snaive


def test_causal_lags_and_conformal():
    x_mat, y_vec = build_causal_lags(np.arange(30, dtype=float))
    assert x_mat.shape == (18, 4) and y_vec[0] == 12.0
    conf = split_conformal_interval(np.arange(60, dtype=float), np.arange(60, dtype=float) + 1.0)
    assert conf["radius"] >= 0.99 and conf["empirical_coverage"] == 1.0


def test_stress_cashflow():
    net = stress_test_cashflow(np.array([100.0]), np.array([80.0]), rev_shock=-0.20)
    assert np.isclose(net[0], 80.0 - 76.0)
