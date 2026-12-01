# Module 06 Exercise Solutions

Complete solutions for Section 11 exercises across `01`–`10`.

## Lesson 01 — Problem Formulation & Baselines
- Binary entropy $H(\\bar{y}) = -(\\bar{y}\\ln \\bar{y} + (1-\\bar{y})\\ln(1-\\bar{y}))$ equals constant-prior `DummyClassifier` log loss on training data.
- `DummyRegressor(strategy="median")` beats `"mean"` on MAE because the median minimizes $L_1$ loss.

## Lesson 02 — Bias-Variance & Learning Curves
- Bagging averages independent trees to reduce variance; boosting sequentially fits residual errors to reduce bias.
- For `DecisionTreeClassifier`, small `max_depth=1..2` has high bias (both train/val errors high); large `max_depth=16` has near-zero train error and high val error (high variance).

## Lesson 03 — Splitting Strategies
```python
class ScratchTimeSeriesSplit:
    def __init__(self, n_splits: int = 5) -> None:
        self.n_splits = n_splits

    def split(self, X: np.ndarray):
        n = len(X)
        fold_size = n // (self.n_splits + 1)
        for k in range(1, self.n_splits + 1):
            split_pt = k * fold_size
            yield np.arange(0, split_pt), np.arange(split_pt, min(split_pt + fold_size, n))
```

## Lesson 04 — Hyperparameter Tuning
```python
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV
# RandomizedSearchCV(pipe, {"logisticregression__C": loguniform(1e-3, 1e2)}, n_iter=15, cv=cv, random_state=42)
```

## Lesson 05 — Pipelines & ColumnTransformers
- Modifying `__init__` args breaks `sklearn.base.clone`, which checks `getattr(est, k) is v` by object identity.

## Lesson 06 — Class Imbalance & SMOTE
- `bayes_prior_recalibrate(0.5, 0.02, 0.5) == 0.02`.

## Lesson 07 — Thresholds & Calibration
```python
from scipy.optimize import minimize_scalar
# Minimize cross-entropy on validation logits Z / T for scalar T > 0.
```

## Lesson 08 — Explainability
```python
def scratch_pdp_1d(model, X: np.ndarray, col_idx: int, grid: np.ndarray) -> np.ndarray:
    out = []
    for val in grid:
        Xp = X.copy()
        Xp[:, col_idx] = val
        out.append(float(np.mean(model.predict_proba(Xp)[:, 1])))
    return np.array(out)
```

## Lesson 09 — Error Analysis & Model Selection
```python
def paired_bootstrap_auc_diff(y_true, p_a, p_b, n_boot=500):
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y_true[idx], p_b[idx]) - roc_auc_score(y_true[idx], p_a[idx]))
    return tuple(np.percentile(diffs, [2.5, 97.5]))
```

## Lesson 10 — Fairness, Robustness & Reproducibility
- Proxy variables (`employment_years`, `zip_code`, `income`) carry strong correlation with protected attributes like age/gender, so dropping the sensitive column alone does not guarantee parity.
