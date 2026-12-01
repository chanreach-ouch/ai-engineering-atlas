"""Modular multi-series financial forecasting and risk scenario utilities."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


def build_causal_lags(series: np.ndarray, lags: tuple[int, ...] = (1, 2, 3, 12)) -> tuple[np.ndarray, np.ndarray]:
    """Construct causal lag feature matrix and aligned target without future leakage."""
    max_l = max(lags)
    xs, ys = [], []
    for t in range(max_l, len(series)):
        xs.append([series[t - lag] for lag in lags])
        ys.append(series[t])
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def walk_forward_ridge(
    series: np.ndarray,
    min_train: int = 60,
    lags: tuple[int, ...] = (1, 2, 3, 12),
    alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Run strictly expanding-window 1-step walk-forward backtest against Seasonal Naive."""
    preds, naive, actuals = [], [], []
    for t in range(min_train, len(series)):
        x_tr, y_tr = build_causal_lags(series[:t], lags=lags)
        x_next = np.array([[series[t - lag] for lag in lags]], dtype=np.float64)
        model = Ridge(alpha=alpha).fit(x_tr, y_tr)
        preds.append(float(model.predict(x_next)[0]))
        naive.append(float(series[t - 12]))
        actuals.append(float(series[t]))
    return {
        "actual": np.asarray(actuals, dtype=np.float64),
        "ridge": np.asarray(preds, dtype=np.float64),
        "snaive": np.asarray(naive, dtype=np.float64),
    }


def split_conformal_interval(
    actuals: np.ndarray,
    preds: np.ndarray,
    cal_split: int = 30,
    coverage: float = 0.90,
) -> dict[str, np.ndarray | float]:
    """Calibrate finite-sample split conformal half-width on early residuals and evaluate held-out slice."""
    cal_err = np.abs(actuals[:cal_split] - preds[:cal_split])
    n_cal = len(cal_err)
    q_level = min(1.0, float(np.ceil((n_cal + 1) * coverage) / n_cal))
    radius = float(np.quantile(cal_err, q_level))
    eval_lo = preds[cal_split:] - radius
    eval_hi = preds[cal_split:] + radius
    emp_cov = float(np.mean((actuals[cal_split:] >= eval_lo) & (actuals[cal_split:] <= eval_hi)))
    return {"radius": radius, "lower": eval_lo, "upper": eval_hi, "empirical_coverage": emp_cov}


def stress_test_cashflow(
    rev_forecast: np.ndarray,
    exp_forecast: np.ndarray,
    rev_shock: float = -0.20,
) -> np.ndarray:
    """Apply downside revenue stress shock while fixed expense commitments lag downward adjustment."""
    stressed_rev = rev_forecast * (1.0 + rev_shock)
    return stressed_rev - (exp_forecast * 0.95)
