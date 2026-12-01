# Module 15 — Capstone Projects

## Overview
Six portfolio-grade, end-to-end engineering capstones integrating all curriculum foundations from Modules 00–14. Every project contains modular `src/` Python code, automated `tests/` suites, architecture documentation, hardware/dataset notes, and two runnable notebooks:
- `01_Data_Modeling_and_Experiments.ipynb`: Exploration, feature engineering, baseline vs advanced modeling, and validation experiments.
- `02_Evaluation_Deployment_and_Analysis.ipynb`: Calibration/diagnostics, error analysis, FastAPI service/inference verification, monitoring/limits, and business analysis.

## Capstone Directory Index
| # | Project | Core Focus | Folder |
|---|---|---|---|
| 01 | **Financial Forecasting Platform** | Multi-series SARIMAX/Ridge/GradientBoosting, conformal intervals, scenario shocks, FastAPI | [Capstone_01_Financial_Forecasting_Platform](Capstone_01_Financial_Forecasting_Platform/README.md) |
| 02 | **Banking Credit Risk & Fraud** | Class imbalance, threshold expected-cost optimization, calibration, SHAP-style attribution, fairness audit | [Capstone_02_Banking_Credit_Risk_and_Fraud](Capstone_02_Banking_Credit_Risk_and_Fraud/README.md) |
| 03 | **Khmer Document Intelligence** | Unicode NFC & Khmer normalization, synthetic doc bbox detection, OCR decoding, CER/WER & JSON extraction | [Capstone_03_Khmer_Document_Intelligence](Capstone_03_Khmer_Document_Intelligence/README.md) |
| 04 | **GPT Language Model From Scratch** | BPE tokenizer, causal self-attention, RoPE/RMSNorm Mini-GPT training, checkpointing, PPL & decoding | [Capstone_04_GPT_Language_Model_From_Scratch](Capstone_04_GPT_Language_Model_From_Scratch/README.md) |
| 05 | **Production RAG & AI Agent** | Hybrid BM25+Dense RRF retrieval, citation audit, Pydantic tool agent, prompt-injection defense & FastAPI | [Capstone_05_Production_RAG_and_AI_Agent](Capstone_05_Production_RAG_and_AI_Agent/README.md) |
| 06 | **End-to-End Production AI Platform** | SQL store, Data Contract, Pure-JSON SHA-256 Registry, FastAPI serving, PSI drift monitor & CI gates | [Capstone_06_End_to_End_Production_AI_Platform](Capstone_06_End_to_End_Production_AI_Platform/README.md) |

## Running Capstone Unit Tests
```bash
pytest 15_Capstone_Projects
```
