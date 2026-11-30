# AGENTS.md — Operational Guide for AI Engineering: Zero to Advanced

## Purpose
This repository is a self-paced, notebook-first university-level curriculum in Artificial Intelligence, Machine Learning, Data Science, and AI Engineering.

## Repository Conventions
1. **Modules**: `00_Python_and_Environment` through `15_Capstone_Projects`.
2. **Notebooks**: Every concept/algorithm notebook must contain the 14 standard sections:
   - Section 1: Introduction
   - Section 2: Intuitive Explanation
   - Section 3: Mathematical Foundations (LaTeX with symbol definitions + worked numerical example)
   - Section 4: Algorithm Walkthrough (inputs, outputs, pseudocode, manual step)
   - Section 5: Implementation from Scratch (Python/NumPy + numerical gradient/sanity checks where applicable)
   - Section 6: Professional Implementation (industry libraries + comparison)
   - Section 7: Visualization (labeled educational plots)
   - Section 8: Model Evaluation (metrics, limitations, leakage prevention)
   - Section 9: Real-World Application (clearly distinguishing synthetic vs real data)
   - Section 10: Common Mistakes and Debugging
   - Section 11: Exercises (Beginner, Intermediate, Advanced; starter code only)
   - Section 12: Interview Preparation (questions + answers)
   - Section 13: Summary and Mastery Checklist
   - Section 14: References and Next Lesson
3. **Solutions**: Stored separately in `solutions/<module_dir>/` rather than inside the lesson notebooks.
4. **Assessments**: Stored in each module directory as `ASSESSMENT.md` (with solutions in `solutions/<module_dir>/ASSESSMENT_SOLUTIONS.md`).
5. **Reproducibility**: Always set fixed random seeds (`42`), use relative paths from the notebook or repo root (`Path`), and auto-detect CPU/CUDA (`device = "cuda" if torch.cuda.is_available() else "cpu"`).
6. **Hardware Discipline**: Designed for a laptop with Ryzen 7, RTX 4060 (8 GB VRAM), and 16 GB RAM. Keep default runs lightweight and CPU-safe; never commit large checkpoints or multi-GB raw datasets.

## Validation & Resuming Protocol
When resuming work in this repository:
1. Read `AGENTS.md` (this file).
2. Read `reports/DEVELOPMENT_STATE.md`.
3. Inspect `configs/curriculum_manifest.json`.
4. Check `git status` and recent commits.
5. Review `reports/VALIDATION_REPORT.json` and `reports/NEXT_ACTIONS.md`.
6. Run `python scripts/validate_notebooks.py --quick` after edits to verify integrity.
