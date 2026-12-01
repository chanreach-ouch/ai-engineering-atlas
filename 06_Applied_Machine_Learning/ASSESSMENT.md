# Module 06 Assessment — Applied Machine Learning

1. **Learning Curves Diagnosis (20 pts)**: Sketch/describe how training error and validation error evolve with sample size $n$ for (a) a high-bias linear underfit and (b) a high-variance deep unpruned tree. Which one benefits from collecting 5x more rows?
2. **Nested Cross-Validation (20 pts)**: Why does reporting `best_score_` from `GridSearchCV` directly slightly overestimate generalization performance, and how does nested CV fix this?
3. **Probability Calibration vs ROC-AUC (20 pts)**: Can a model have `ROC-AUC = 0.92` yet terrible Brier score and log loss? Give a concrete mechanism and explain Platt scaling vs Isotonic regression.
4. **SHAP vs Permutation Importance (20 pts)**: What happens to Permutation Importance when two features are strongly correlated ($r = 0.96$), and how does TreeSHAP behave differently?
5. **Fairness Trade-Offs (20 pts)**: Define Demographic Parity and Equalized Odds, and explain Kleinberg/Chouldechova's impossibility result when base rates differ across groups.
