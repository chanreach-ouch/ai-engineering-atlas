# Study Guide — How to Learn Independently with This Repository

## 1. The 14-Section Notebook Method
Every concept notebook is structured so you move from **intuition → mathematics → from-scratch code → production library → evaluation → pitfalls → exercises**:
1. Read **Sections 1–2** carefully to build mental models before touching equations.
2. Work through **Section 3** with pen and paper. Verify at least one numerical example by hand.
3. Study **Section 4** (pseudocode) and run **Section 5** (from-scratch NumPy/PyTorch) cell by cell. Watch intermediate shapes and gradients.
4. Compare your from-scratch code against **Section 6** (Scikit-learn/PyTorch/Statsmodels) to confirm identical behavior within numerical tolerance.
5. Inspect **Sections 7–10** to understand failure modes, evaluation traps, and leakage.
6. Complete **Section 11 (Exercises)** *before* opening `solutions/<module>/`.
7. Practice **Section 12 (Interview Questions)** aloud without looking at the answers.

## 2. Recommended Daily Study Routine (3–4 Hours/Day)
- **Block 1 (45 min)**: Read Sections 1–4 and derive equations on paper.
- **Block 2 (75 min)**: Execute Sections 5–9, tweak hyperparameters, and inspect plots.
- **Block 3 (60 min)**: Solve Beginner and Intermediate exercises independently; compare with `solutions/`.
- **Block 4 (30 min)**: Review Section 12 interview prompts and update your progress checkbox.

## 3. Rules for Genuine Mastery
- Never skip **from-scratch implementations** when learning a foundational algorithm for the first time.
- Always check **data splits before preprocessing** (fit scalers/imputers/encoders on training folds only).
- Compare every time-series model against **naive and seasonal-naive baselines** before celebrating metrics.
- Keep your `seed = 42` reproducible, inspect tensor/array shapes at every step, and document limitations honestly.
