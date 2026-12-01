"""Unit tests for Capstone 02 Banking Credit Risk and Fraud."""

import sys
from pathlib import Path

import numpy as np

CAP_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(CAP_SRC))

from risk_engine import expected_calibration_error, expected_loss_threshold, subgroup_parity_report


def test_expected_loss_favors_low_cutoff_when_fn_high():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.35, 0.25, 0.15, 0.10, 0.05, 0.05])
    res = expected_loss_threshold(y, p, fn_cost=2000.0, fp_cost=100.0)
    assert res["threshold"] <= 0.26 and res["min_cost_usd"] == 0.0


def test_ece_perfect_zero():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p) == 0.0


def test_parity_report():
    rep = subgroup_parity_report(np.array([1, 0, 1, 0]), np.array([1, 0, 1, 0]), np.array(["A", "A", "B", "B"]))
    assert rep["disparate_impact_ratio"] == 1.0 and rep["equal_opportunity_gap"] == 0.0
