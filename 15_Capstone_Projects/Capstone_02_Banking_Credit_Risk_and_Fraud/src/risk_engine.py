"""Banking credit risk & fraud threshold optimization, calibration, and fairness helpers."""

from __future__ import annotations

import numpy as np


def expected_loss_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    fn_cost: float = 2000.0,
    fp_cost: float = 150.0,
) -> dict[str, float]:
    """Find probability cutoff minimizing total dollar expected risk cost."""
    best_t, min_cost = 0.5, float("inf")
    for t in np.linspace(0.02, 0.90, 45):
        pred = (probs >= t).astype(int)
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        cost = fn * fn_cost + fp * fp_cost
        if cost < min_cost:
            best_t, min_cost = float(t), float(cost)
    return {"threshold": best_t, "min_cost_usd": min_cost}


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 8) -> float:
    """Compute binned Expected Calibration Error (ECE)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def subgroup_parity_report(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Audit Disparate Impact Ratio and Equal Opportunity Gap across protected/region segments."""
    srs, tprs = [], []
    for g in sorted(set(groups.tolist())):
        m = groups == g
        srs.append(float(np.mean(y_pred[m] == 1)))
        pos = m & (y_true == 1)
        tprs.append(float(np.mean(y_pred[pos] == 1)) if np.any(pos) else 0.0)
    return {
        "disparate_impact_ratio": min(srs) / max(max(srs), 1e-12),
        "equal_opportunity_gap": max(tprs) - min(tprs),
    }
