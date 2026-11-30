# Learning Roadmap — AI Engineering: Zero to Advanced

This roadmap provides prerequisite-driven schedules and career pathways across **16 modules (204 notebooks, ~629 estimated study hours)**.

> **Important Note**: Estimated hours and study schedules are planning guides, not guarantees of mastery. Genuine technical competence comes from deriving the mathematics yourself, implementing algorithms from scratch without peeking, completing exercises, and building end-to-end projects.

---

## 1. Module Dependency Graph

```text
00 Python & Environment
 └──▶ 01 Mathematics for AI ──▶ 02 Probability & Statistics
        │                             │
        └──────────────┬──────────────┘
                       ▼
        03 Data Science & Preprocessing
                       │
                       ▼
        04 Supervised Machine Learning ──▶ 05 Unsupervised ML ──▶ 06 Applied ML
                       │                                               │
                       ├──▶ 07 Time-Series & Financial Forecasting     │
                       │                                               │
                       ▼                                               ▼
        08 Deep Learning & PyTorch ───────────────────────────▶ 14 Data Eng & MLOps
                │                                                      │
                ├──▶ 09 Computer Vision (incl. Khmer OCR)              │
                │                                                      │
                ├──▶ 10 Natural Language Processing                    │
                │         │                                            │
                │         ▼                                            │
                │    11 Transformers & LLMs ──▶ 12 GenAI, RAG & Agents │
                │                                                      │
                └──▶ 13 Reinforcement Learning                         │
                                                                       ▼
                                                        15 Capstone Projects (01–06)
```

---

## 2. Two Recommended Study Schedules

### Schedule A: Standard Comprehensive Track (9–12 Months at 3–4 hrs/day)
Completes **all 204 notebooks** (required + optional advanced lessons), all module assessments, and all 6 capstones.

| Months | Modules Covered | Est. Hours | Milestones |
| :--- | :--- | :---: | :--- |
| **Month 1** | `00_Python_and_Environment` + `01_Mathematics_for_AI` (Part 1) | ~45h | EDA Mini-Project; Linear Algebra assessments |
| **Month 2** | `01_Mathematics_for_AI` (Part 2) + `02_Probability_and_Statistics` | ~58h | Optimization Library from Scratch; Financial A/B Testing |
| **Month 3** | `03_Data_Science_and_Preprocessing` + `04_Supervised_Machine_Learning` (Part 1) | ~55h | Banking EDA Mini-Project; Linear & Logistic from Scratch |
| **Month 4** | `04_Supervised_Machine_Learning` (Part 2) + `05_Unsupervised_Machine_Learning` | ~60h | Credit Scoring Mini-Project; Segmentation & Anomaly Detection |
| **Month 5** | `06_Applied_Machine_Learning` + `07_Time_Series_and_Financial_Forecasting` | ~70h | Fraud Detection + Explainability; Financial Forecasting System |
| **Month 6** | `08_Deep_Learning_and_PyTorch` + `09_Computer_Vision` (Part 1) | ~60h | NumPy Autodiff & PyTorch Classifier |
| **Month 7** | `09_Computer_Vision` (Part 2) + `10_Natural_Language_Processing` | ~55h | Khmer Document OCR Pipeline; Multilingual Khmer NLP |
| **Month 8** | `11_Transformers_and_LLMs` | ~49h | Mini-GPT Trained from Scratch + LoRA |
| **Month 9** | `12_Generative_AI_RAG_and_Agents` + `13_Reinforcement_Learning` | ~70h | Khmer/English RAG Agent; Simulated RL Agent |
| **Month 10** | `14_Data_Engineering_and_MLOps` | ~43h | Deployed & Monitored FastAPI + Docker ML System |
| **Months 11–12** | `15_Capstone_Projects` (Capstones 01–06) | ~72h | Six portfolio-grade end-to-end systems |

### Schedule B: Accelerated Essential Track (~6 Months at 3–4 hrs/day)
Prioritizes **required lessons** (`required: true` in [curriculum_manifest.json](configs/curriculum_manifest.json)) and 2–3 capstones aligned with your target role (~420–450 hours). Skip `required: false` optional deep-dives (e.g., Kernel SVR, ICA, Apriori, VECM, GANs, Diffusion, Feature Stores) on the first pass and return later as needed.

---

## 3. Career-Specific Learning Pathways

1. **Data Scientist**: `00` → `01` → `02` → `03` → `04` → `05` → `06` → `07` (core) → `14` (SQL/Spark/MLflow) → Capstones `01`, `02`.
2. **AI / ML Engineer**: `00` → `01` → `02` → `03` → `04` → `05` → `06` → `08` → `10` → `11` → `12` → `14` → Capstones `02`, `05`, `06`.
3. **LLM Engineer**: `00` → `01` → `02` → `04` (linear/logistic/softmax) → `08` → `10` → `11` (all) → `12` (RAG & Agents) → `14` (FastAPI/LLMOps) → Capstones `04`, `05`.
4. **Computer Vision Engineer**: `00` → `01` → `02` → `04` → `08` → `09` (all incl. Khmer OCR) → `11` (attention) → `12` (VAE/Diffusion/VLM) → `14` (serving) → Capstone `03`.
5. **Data Engineer**: `00` → `02` (core stats) → `03` (SQL, cleaning, leakage) → `06` (pipelines) → `14` (PostgreSQL, Spark, Parquet, Airflow, Docker, CI/CD) → Capstone `06`.
6. **Financial Data Scientist**: `00` → `01` → `02` (all incl. Bayesian & Monte Carlo) → `03` → `04` (trees & boosting) → `05` (anomaly) → `06` (calibration & cost) → `07` (all incl. ARIMA, GARCH, walk-forward) → Capstones `01`, `02`.
