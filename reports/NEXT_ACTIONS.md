# Next Actions & Maintenance Guide

All planned curriculum milestones (`00_Python_and_Environment` through `15_Capstone_Projects`, `204 / 204` notebooks) are complete and validated. Recommended optional next steps for the student:

1. **Optional GPU / Extended `.venv` Setup**:
   ```bash
   python -m venv .venv
   # Activate .venv, then install core + CUDA PyTorch + optional libraries:
   pip install -r requirements.txt -r requirements-advanced.txt
   ```
2. **Study Workflow**:
   - Open `ROADMAP.md` and `CURRICULUM.md` to pick your track (Data Scientist, ML Engineer, LLM/RAG Engineer, MLOps, Financial Data Scientist).
   - Work sequentially through module notebooks in VS Code (`Shift+Enter`), complete Section 11 exercises independently before checking `solutions/<module>/EXERCISE_SOLUTIONS.md`, and complete each module's `ASSESSMENT.md`.
3. **Continuous Verification**:
   ```bash
   pytest
   ruff check src tests scripts
   python scripts/validate_notebooks.py --quick
   ```
