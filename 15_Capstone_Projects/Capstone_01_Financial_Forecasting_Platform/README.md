# Capstone 01 — Financial Forecasting Platform

## Problem Statement & Business Requirements
Corporate FP&A teams require accurate 6-to-12-month projections across Revenue, Operating Expenses, and Cash Flow with calibrated uncertainty intervals and downside liquidity stress scenarios rather than brittle single-point spreadsheets.
- **Accuracy gate**: Beat Seasonal Naive (`lag=12`) baseline RMSE/MASE out of sample across walk-forward splits.
- **Risk calibration**: Deliver ~90% Split Conformal prediction intervals without assuming Gaussian homoscedasticity.
- **Serving readiness**: Expose validated `/forecast` REST scoring via FastAPI (`TestClient`).

## Architecture Diagram
```mermaid
flowchart LR
    A["Synthetic Financial Time Series"] --> B["Causal Lag/Rolling Feature Builder"]
    B --> C["Walk-Forward Backtest (Ridge vs HGB vs Seasonal Naive)"]
    C --> D["Split Conformal Calibration"]
    C --> E["Scenario Stress Engine (-20% Shock)"]
    D --> F["FastAPI Serving Endpoint (/predict_horizon)"]
```

## Dataset Documentation
Uses `src/course_utils/datasets.py::generate_financial_timeseries_dataset(seed=42, n_months=120)` (**synthetic** monthly corporate financials with trend, annual seasonality, and correlated expense/profit/cash flow drivers). Clearly distinguishable from confidential live ERP ledgers.

## Deployment & Testing
```bash
pytest 15_Capstone_Projects/Capstone_01_Financial_Forecasting_Platform/tests
```

## Limitations & Portfolio Value
- Trained on 120 synthetic monthly steps (`10` years); sudden unprecedented structural breaks violate conformal exchangeability until recalibrated with Adaptive Conformal Inference (ACI).
- Demonstrates clean separation between causal feature engineering, walk-forward evaluation, uncertainty quantification, and typed REST deployment.
