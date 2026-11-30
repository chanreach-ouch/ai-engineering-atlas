# AI Engineering: Zero to Advanced

A complete, self-paced, university-level curriculum in **Artificial Intelligence, Machine Learning, Data Science, and AI Engineering**, designed as an interactive Jupyter Notebook textbook, mathematical reference, laboratory, interview preparation guide, and professional portfolio.

## Curriculum Scope
- **16 Modules** (`00_Python_and_Environment` through `15_Capstone_Projects`)
- **204 Notebooks** (~629 estimated study hours) covering foundational Python and Mathematics through Deep Learning, Computer Vision, Khmer OCR, NLP, Transformers/LLMs from scratch, RAG & AI Agents, Reinforcement Learning, Data Engineering (PySpark/PostgreSQL), and MLOps (FastAPI/Docker/Monitoring)
- **6 Portfolio-Ready Capstone Projects** with modular source code, tests, evaluation, and deployment guides
- **Consistent 14-Section Lesson Structure** combining intuition, rigorous LaTeX derivations, worked numerical examples, from-scratch NumPy/PyTorch implementations, professional library equivalents, visualizations, evaluation, real-world/synthetic applications, debugging, tiered exercises (with separate solutions under `solutions/`), and interview preparation

## Hardware & Environment Design
- **Target Hardware**: Windows/Linux/macOS laptop (tested on AMD Ryzen 7, NVIDIA RTX 4060 8 GB VRAM, 16 GB RAM)
- **CPU-First Core**: Foundational modules (`00`–`08` and core ML/TS/NLP) run cleanly on CPU with small, reproducible datasets and fixed random seeds (`42`).
- **Auto-Detected CUDA**: Deep Learning, Vision, and LLM notebooks automatically use CUDA when available and fall back smoothly to CPU.

## Quick Start (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
# Optional advanced stack (PySpark, PEFT, Gymnasium, MLflow, Plotly):
# pip install -r requirements-advanced.txt
pytest
python scripts/check_progress.py
```

## Quick Start (Linux / macOS)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest
python scripts/check_progress.py
```

## Key Navigation
- [Learning Roadmap & Schedules](ROADMAP.md)
- [Complete Syllabus](CURRICULUM.md)
- [How to Study Effectively](STUDY_GUIDE.md)
- [Progress Tracker](PROGRESS.md)
- [Glossary](GLOSSARY.md)
- [Cheatsheets](CHEATSHEETS.md)
- [Technical Interview Guide](INTERVIEW_GUIDE.md)
- [Verified References](REFERENCES.md)
- **Recommended First Notebook**: [01_Python_Fundamentals_and_Control_Flow.ipynb](00_Python_and_Environment/01_Python_Fundamentals_and_Control_Flow.ipynb)
