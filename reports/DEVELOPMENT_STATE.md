# Development State

- **Last Updated**: 2026-11-30
- **Current Batch**: Batch 1 — Foundations (`00_Python_and_Environment`, `01_Mathematics_for_AI`, `02_Probability_and_Statistics`)
- **Completed Batches**: Batch 0 (Planning & Infrastructure)
- **Completed Notebooks**: 0 / 204
- **Remaining Notebooks**: 204 / 204
- **Last Successful Validation**: Batch 0 QA (`pytest`: 3/3 passed; `ruff check src tests scripts`: 0 errors; `scripts/validate_notebooks.py --quick`: clean)
- **Current Blockers**: None for core curriculum (`00`–`08`, `10`–`12` core). Note that optional packages in `requirements-advanced.txt` (`lightgbm`, `catboost`, `peft`, `pyspark`, `gymnasium`, `mlflow`, `plotly`, `torchvision`) are not installed in the system Python environment (we do not modify system-wide Python; advanced notebooks will detect availability cleanly and document `requirements-advanced.txt`).
- **Important Architectural Decisions**:
  1. **204-notebook curriculum** across 16 modules (`00_Python_and_Environment` through `15_Capstone_Projects`, including 6 two-part capstone projects).
  2. **Shared utilities (`src/course_utils`)**: deterministic synthetic datasets (`business_eda.csv`, `credit_risk.csv`, `financial_timeseries.csv`, `fraud_transactions.csv`), reproducible seeding (`set_seed(42)`), and automatic `cpu`/`cuda` device detection.
  3. **Automated QA (`scripts/validate_notebooks.py`)**: validates nbformat v4.5 JSON schema, metadata, Python syntax compilation, 14-section structure, relative links, placeholder detection, and isolated kernel execution via `nbclient`, syncing directly with `configs/curriculum_manifest.json`, `PROGRESS.md`, and `reports/CURRICULUM_COVERAGE.json`.
- **Next Exact Action**: Implement Module `00_Python_and_Environment` (README, 10 notebooks, `ASSESSMENT.md`, and `solutions/00_Python_and_Environment/`), then Modules `01_Mathematics_for_AI` and `02_Probability_and_Statistics`, validate and execute all Batch 1 notebooks.
