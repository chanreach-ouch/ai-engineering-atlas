# Capstone 06 — End-to-End Production AI Platform

## Problem Statement & Business Requirements
Tie Data Engineering, ML System Design, Safe Serialization, Serving, Behavioral CI, and Drift Monitoring into one unified platform: SQLite data contracts $\to$ content-hashed Pure-JSON Model Registry (`DEV -> STAGING -> PROD`) $\to$ FastAPI `/predict` + `/health/ready` (`TestClient`) $\to$ live **PSI Drift Detection** & monitoring dashboard.

## Architecture Diagram
```mermaid
flowchart LR
    A["SQLite Store + Data Contract"] --> B["Training & Threshold Tuning"]
    B --> C["Pure-JSON + SHA-256 Registry"]
    C --> D["Behavioral CI Gate (Monotonicity + Min AUC)"]
    D --> E["FastAPI TestClient Serving + JSON Logs"]
    E --> F["PSI Covariate Drift Monitor"]
```

## Dataset Documentation
Uses `src/course_utils/datasets.py::generate_credit_risk_dataset(seed=42, n_rows=2000)` ingested via relational SQLite with schema contracts.

## Deployment & Testing
```bash
pytest 15_Capstone_Projects/Capstone_06_End_to_End_Production_AI_Platform/tests
```

## Limitations & Portfolio Value
- Uses SQLite and pure-JSON linear weights for zero-dependency offline execution; production equivalents swap SQLite/dict registry cleanly for PostgreSQL + S3 + MLflow/FastAPI workers inside multi-stage Docker containers.
