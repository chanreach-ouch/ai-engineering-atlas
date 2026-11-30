"""Deterministic synthetic dataset generators for educational exercises and capstones.

All datasets generated here are explicitly labeled as synthetic and use fixed seeds
for full reproducibility on CPU laptops without requiring large external downloads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .env import get_repo_root


def generate_business_eda_dataset(seed: int = 42, n_rows: int = 1200) -> pd.DataFrame:
    """Generate a realistic synthetic retail/e-commerce transaction dataset."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="6h")
    regions = rng.choice(["Phnom Penh", "Siem Reap", "Battambang", "Sihanoukville"], size=n_rows, p=[0.5, 0.22, 0.15, 0.13])
    categories = rng.choice(["Electronics", "Apparel", "Groceries", "Home", "Books"], size=n_rows, p=[0.22, 0.24, 0.28, 0.16, 0.10])
    channels = rng.choice(["Mobile App", "Web", "In-Store"], size=n_rows, p=[0.48, 0.32, 0.20])

    base_price = np.where(
        categories == "Electronics", 180.0,
        np.where(categories == "Home", 75.0,
        np.where(categories == "Apparel", 42.0,
        np.where(categories == "Books", 22.0, 28.0)))
    )
    quantity = rng.integers(1, 6, size=n_rows)
    unit_price = np.round(base_price * rng.lognormal(mean=0.0, sigma=0.35, size=n_rows), 2)
    discount_pct = rng.choice([0.0, 0.05, 0.10, 0.15, 0.25], size=n_rows, p=[0.50, 0.20, 0.15, 0.10, 0.05])
    gross_revenue = np.round(quantity * unit_price * (1.0 - discount_pct), 2)
    cost_ratio = rng.uniform(0.52, 0.74, size=n_rows)
    profit = np.round(gross_revenue * (1.0 - cost_ratio), 2)

    df = pd.DataFrame({
        "order_id": [f"ORD-{100000 + i}" for i in range(n_rows)],
        "customer_id": rng.integers(1000, 1450, size=n_rows),
        "order_timestamp": dates,
        "region": regions,
        "category": categories,
        "channel": channels,
        "quantity": quantity,
        "unit_price_usd": unit_price,
        "discount_pct": discount_pct,
        "revenue_usd": gross_revenue,
        "profit_usd": profit,
        "returned": rng.binomial(1, p=np.where(categories == "Apparel", 0.09, 0.03)),
    })

    # Inject realistic data quality artifacts for Module 03 cleaning lessons
    missing_idx = rng.choice(n_rows, size=int(0.02 * n_rows), replace=False)
    df.loc[missing_idx[: len(missing_idx) // 2], "discount_pct"] = np.nan
    df.loc[missing_idx[len(missing_idx) // 2 :], "region"] = np.nan
    return df


def generate_credit_risk_dataset(seed: int = 42, n_rows: int = 2000) -> pd.DataFrame:
    """Generate a synthetic consumer loan default dataset (clearly synthetic)."""
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 68, size=n_rows)
    annual_income = np.round(rng.lognormal(mean=10.3, sigma=0.55, size=n_rows), 2)
    debt_to_income = np.clip(rng.normal(0.32, 0.14, size=n_rows), 0.02, 0.95)
    credit_utilization = np.clip(rng.beta(2.2, 3.5, size=n_rows), 0.01, 0.99)
    num_late_payments = rng.poisson(lam=0.7, size=n_rows)
    loan_amount = np.round(np.clip(annual_income * rng.uniform(0.15, 0.75, size=n_rows), 1000, 60000), 2)
    employment_years = np.clip(rng.exponential(scale=5.5, size=n_rows), 0.0, 40.0)
    loan_purpose = rng.choice(["debt_consolidation", "business", "education", "home", "medical"], size=n_rows)

    logit = (
        -3.1
        + 2.8 * debt_to_income
        + 2.1 * credit_utilization
        + 0.65 * num_late_payments
        - 0.000018 * annual_income
        - 0.06 * employment_years
        + 0.45 * (loan_purpose == "business").astype(float)
    )
    prob_default = 1.0 / (1.0 + np.exp(-logit))
    defaulted = rng.binomial(1, prob_default)

    return pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "debt_to_income": np.round(debt_to_income, 4),
        "credit_utilization": np.round(credit_utilization, 4),
        "num_late_payments": num_late_payments,
        "loan_amount": loan_amount,
        "employment_years": np.round(employment_years, 2),
        "loan_purpose": loan_purpose,
        "defaulted": defaulted,
    })


def generate_financial_timeseries_dataset(seed: int = 42, n_months: int = 120) -> pd.DataFrame:
    """Generate a 10-year monthly synthetic corporate financial dataset (revenue, expense, profit, cash_flow)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=n_months, freq="MS")
    t = np.arange(n_months, dtype=float)
    trend = 120_000.0 + 1_350.0 * t + 4.5 * (t ** 2)
    seasonal = 18_000.0 * np.sin(2 * np.pi * t / 12.0) + 7_500.0 * np.cos(4 * np.pi * t / 12.0)
    macro_shock = np.where((t >= 50) & (t <= 56), -22_000.0, 0.0)
    revenue = np.round(trend + seasonal + macro_shock + rng.normal(0, 6_500.0, size=n_months), 2)

    fixed_cost = 55_000.0 + 380.0 * t
    variable_cost = 0.48 * revenue + rng.normal(0, 3_200.0, size=n_months)
    expense = np.round(fixed_cost + variable_cost, 2)
    profit = np.round(revenue - expense, 2)
    working_capital_delta = rng.normal(0, 4_500.0, size=n_months)
    cash_flow = np.round(profit + 4_200.0 - working_capital_delta, 2)

    return pd.DataFrame({
        "date": dates,
        "revenue_usd": revenue,
        "expense_usd": expense,
        "profit_usd": profit,
        "cash_flow_usd": cash_flow,
        "marketing_spend_usd": np.round(0.08 * revenue + rng.normal(0, 1_200.0, size=n_months), 2),
    })


def generate_fraud_transactions_dataset(seed: int = 42, n_rows: int = 4000) -> pd.DataFrame:
    """Generate an imbalanced synthetic card transaction fraud dataset (~2.5% fraud)."""
    rng = np.random.default_rng(seed)
    is_fraud = rng.binomial(1, p=0.025, size=n_rows)
    amount = np.where(
        is_fraud == 1,
        rng.lognormal(mean=5.3, sigma=0.9, size=n_rows),
        rng.lognormal(mean=3.5, sigma=0.8, size=n_rows),
    )
    hour = np.where(
        is_fraud == 1,
        rng.choice(np.arange(24), size=n_rows, p=np.array([0.08]*5 + [0.025]*14 + [0.05]*5) / np.sum([0.08]*5 + [0.025]*14 + [0.05]*5)),
        rng.integers(6, 23, size=n_rows),
    )
    distance_from_home_km = np.where(
        is_fraud == 1,
        rng.exponential(scale=85.0, size=n_rows),
        rng.exponential(scale=12.0, size=n_rows),
    )
    tx_velocity_1h = np.where(
        is_fraud == 1,
        rng.poisson(lam=4.2, size=n_rows),
        rng.poisson(lam=0.9, size=n_rows),
    )
    foreign_tx = rng.binomial(1, p=np.where(is_fraud == 1, 0.45, 0.04))
    card_present = rng.binomial(1, p=np.where(is_fraud == 1, 0.15, 0.72))

    return pd.DataFrame({
        "amount_usd": np.round(amount, 2),
        "hour_of_day": hour,
        "distance_from_home_km": np.round(distance_from_home_km, 2),
        "tx_velocity_1h": tx_velocity_1h,
        "foreign_tx": foreign_tx,
        "card_present": card_present,
        "is_fraud": is_fraud,
    })


def save_all_synthetic_datasets(output_dir: Path | None = None) -> Tuple[Path, ...]:
    """Persist core synthetic datasets into datasets/synthetic/."""
    base = output_dir or (get_repo_root() / "datasets" / "synthetic")
    base.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in [
        ("business_eda.csv", generate_business_eda_dataset),
        ("credit_risk.csv", generate_credit_risk_dataset),
        ("financial_timeseries.csv", generate_financial_timeseries_dataset),
        ("fraud_transactions.csv", generate_fraud_transactions_dataset),
    ]:
        p = base / name
        fn().to_csv(p, index=False)
        paths.append(p)
    return tuple(paths)
