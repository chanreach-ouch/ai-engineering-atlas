# Module 00 Assessment Solutions

## Part A — Conceptual & Engineering Questions
1. **Mutable Default Arguments**: Default parameter values are evaluated **once** when `def` executes, not per function call. Mutating `bucket` persists across subsequent calls. Fix with a sentinel:
   ```python
   def append_item(x, bucket=None):
       if bucket is None:
           bucket = []
       bucket.append(x)
       return bucket
   ```
2. **Views vs Copies**: Basic slicing (`arr[1:4]`) returns a **view** sharing the underlying memory buffer (modifying the slice mutates `arr`). Fancy/boolean indexing (`arr[arr > 0]`) returns a **copy** with its own allocated buffer.
3. **Broadcasting**:
   - `(64, 1, 128)` and `(128,)` $\rightarrow$ right-align to `(64, 1, 128)` and `(1, 1, 128)` $\rightarrow$ compatible, output shape `(64, 1, 128)`.
   - `(64, 32)` and `(32,)` $\rightarrow$ right-align to `(64, 32)` and `(1, 32)` $\rightarrow$ compatible, output shape `(64, 32)`.
4. **Generators**: A generator yields one record lazily (`O(1)` memory) instead of materializing all lines simultaneously in RAM (`O(N)` memory), preventing out-of-memory crashes.
5. **Pandas Chained Indexing**: `df[cond]` may return a copy rather than a view; assigning to the second bracket modifies a temporary object. Use `.loc`: `df.loc[df["region"] == "Phnom Penh", "revenue_usd"] = 0`.

## Part B — Coding Solutions
```python
import numpy as np
import pandas as pd


def pairwise_euclidean(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    \"\"\"Compute (n, m) pairwise Euclidean distances between rows of X and Y.\"\"\"
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    sq_dists = (
        np.sum(X ** 2, axis=1, keepdims=True)
        + np.sum(Y ** 2, axis=1, keepdims=True).T
        - 2.0 * (X @ Y.T)
    )
    return np.sqrt(np.maximum(sq_dists, 0.0))


def summarize_sales(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Aggregate regional sales metrics with schema validation.\"\"\"
    required = {"region", "order_id", "revenue_usd", "returned"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return (
        df.groupby("region", dropna=False)
        .agg(
            orders=("order_id", "count"),
            total_revenue=("revenue_usd", "sum"),
            avg_order_value=("revenue_usd", "mean"),
            return_rate=("returned", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
        .reset_index()
    )
```

```python
import pytest
from scipy.spatial.distance import cdist


def test_pairwise_euclidean():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(10, 4))
    Y = rng.normal(size=(7, 4))
    np.testing.assert_allclose(pairwise_euclidean(X, Y), cdist(X, Y), atol=1e-12)


def test_summarize_sales_missing_col():
    with pytest.raises(ValueError, match="Missing required columns"):
        summarize_sales(pd.DataFrame({"region": ["Phnom Penh"]}))
```
