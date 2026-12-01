# Capstone 02 — Banking Credit Risk and Fraud Engine

## Problem Statement & Business Requirements
Credit underwriting and real-time fraud teams operate under extreme class imbalance (`~8-12%` defaults, `~2-4%` fraud) and asymmetric dollar costs. Deploy a calibrated classifier pairing ROC-AUC/PR-AUC benchmarking with expected dollar-loss threshold optimization, local feature attribution, and demographic fairness auditing.

## Architecture Diagram
```mermaid
flowchart LR
    A["Credit & Fraud Synthetic Datasets"] --> B["Stratified Train/Val/Test Split"]
    B --> C["Leakage-Free Preprocessing Pipeline"]
    C --> D["LogReg vs HGB + Sigmoid Calibration"]
    D --> E["Expected Cost Threshold Optimizer"]
    D --> F["Permutation/Linear Attribution & Fairness Audit"]
```

## Dataset Documentation
Uses deterministic synthetic generators `generate_credit_risk_dataset` and `generate_fraud_transactions_dataset` from `src/course_utils/datasets.py`.

## Deployment & Testing
```bash
pytest 15_Capstone_Projects/Capstone_02_Banking_Credit_Risk_and_Fraud/tests
```

## Limitations & Portfolio Value
- Synthetic distributions omit real macroeconomic shock regimes and multi-entity fraud graphs; threshold cost curves depend on lender recovery rate assumptions.
