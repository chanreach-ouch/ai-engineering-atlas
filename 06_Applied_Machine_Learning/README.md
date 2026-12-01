# Module 06 — Applied Machine Learning

## Overview
Bridges core algorithms and production ML engineering: problem framing, bias-variance diagnostics, cross-validation strategies, Bayesian hyperparameter optimization (Optuna), Scikit-learn Pipelines, imbalanced class threshold & probability calibration, SHAP/LIME explainability, error analysis, fairness, and reproducibility.

## Prerequisites
- [Module 04 — Supervised Machine Learning](../04_Supervised_Machine_Learning/README.md)
- [Module 03 — Data Science & Preprocessing](../03_Data_Science_and_Preprocessing/README.md)

## Recommended Study Order
1. [01_Problem_Formulation_and_Baseline_Models.ipynb](01_Problem_Formulation_and_Baseline_Models.ipynb)
2. [02_Bias_Variance_Tradeoff_and_Learning_Curves.ipynb](02_Bias_Variance_Tradeoff_and_Learning_Curves.ipynb)
3. [03_Splitting_Strategies_and_Cross_Validation.ipynb](03_Splitting_Strategies_and_Cross_Validation.ipynb)
4. [04_Hyperparameter_Tuning_Grid_Random_Bayesian_Optuna.ipynb](04_Hyperparameter_Tuning_Grid_Random_Bayesian_Optuna.ipynb)
5. [05_Scikit_Learn_Pipelines_and_ColumnTransformers.ipynb](05_Scikit_Learn_Pipelines_and_ColumnTransformers.ipynb)
6. [06_Class_Imbalance_SMOTE_and_Limitations.ipynb](06_Class_Imbalance_SMOTE_and_Limitations.ipynb)
7. [07_Threshold_Optimization_and_Probability_Calibration.ipynb](07_Threshold_Optimization_and_Probability_Calibration.ipynb)
8. [08_Explainability_Feature_Permutation_SHAP_LIME.ipynb](08_Explainability_Feature_Permutation_SHAP_LIME.ipynb)
9. [09_Error_Analysis_and_Model_Selection.ipynb](09_Error_Analysis_and_Model_Selection.ipynb)
10. [10_Fairness_Robustness_and_Reproducibility.ipynb](10_Fairness_Robustness_and_Reproducibility.ipynb)
11. [11_Mini_Project_Production_Fraud_Detection_Explainable.ipynb](11_Mini_Project_Production_Fraud_Detection_Explainable.ipynb)

## Learning Objectives
- Diagnose high bias vs high variance using learning curves and validation curves.
- Select appropriate splitting schemes (`StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`, nested CV).
- Tune models efficiently with Optuna TPE and encapsulate preprocessing inside `ColumnTransformer` + `Pipeline`.
- Calibrate predicted probabilities (Platt scaling / Isotonic regression) and optimize business cost thresholds.
- Interpret models globally and locally with Permutation Importance, SHAP, and LIME-style local linear surrogates, and audit group fairness metrics.

## Completion Checklist
- [ ] Completed Lessons 01–10 and exercises
- [ ] Completed Explainable Fraud Detection Mini-Project (`11_Mini_Project_Production_Fraud_Detection_Explainable.ipynb`)
- [ ] Passed Module 06 Assessment
