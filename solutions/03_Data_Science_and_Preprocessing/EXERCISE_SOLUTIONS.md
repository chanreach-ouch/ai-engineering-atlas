# Module 03 Exercise Solutions

Complete solutions for Section 11 exercises across `01`–`11`.

## Lesson 01 — Lifecycle & Data Types
- **Modality classification**: JSON logs (Semi-structured), Grayscale X-ray PNG (Image tensor), SQL ledger (Structured tabular), Daily FX rates (Time-series), Support chat (Text).
- **Extended Audit**: Add `s.min()`, `s.max()`, `s.mean()` inside `if pd.api.types.is_numeric_dtype(s)`.
- **Subscription split**: Use `StratifiedGroupKFold` grouped by `user_id` so a user never spans train and test.

## Lesson 02 — SQL Fundamentals & Joins
```sql
SELECT c.cust_id, c.name
FROM customers c
LEFT JOIN orders o ON c.cust_id = o.cust_id
WHERE o.order_id IS NULL;
```
```python
def hash_inner_join(left: list[dict], right: list[dict], key: str) -> list[dict]:
    idx = {}
    for r in right:
        idx.setdefault(r[key], []).append(r)
    out = []
    for l in left:
        for r in idx.get(l[key], []):
            out.append({**l, **r})
    return out
```
- **Avoid many-to-many explosion**: Pre-aggregate `orders` by `cust_id` in one CTE and `support_tickets` by `cust_id` in a second CTE, then join both CTEs to `customers`.

## Lesson 03 — SQL CTEs & Window Functions
```sql
-- Top-2 largest transactions per customer
WITH ranked AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY cust_id ORDER BY amount DESC, tx_date DESC) AS rk
    FROM transactions
)
SELECT * FROM ranked WHERE rk <= 2;

-- Cumulative average excluding current row
SELECT cust_id, tx_date, amount,
       AVG(amount) OVER (
           PARTITION BY cust_id ORDER BY tx_date
           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
       ) AS hist_avg_excl_current
FROM transactions;
```

## Lesson 04 — Systematic EDA
```python
def list_skewed_columns(df, cols, threshold=1.0):
    return [c for c in cols if abs(df[c].skew()) > threshold]
```

## Lesson 05 — Missing Values & Outliers
```python
def iqr_bounds(x, k=1.5):
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)

class ScratchIQRClipper:
    def __init__(self, k=1.5):
        self.k = k
    def fit(self, X):
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lo_ = q1 - self.k * iqr
        self.hi_ = q3 + self.k * iqr
        return self
    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)
```

## Lesson 06 — Feature Scaling
- Trees split on single-feature orderings (`x_j <= threshold`), which are invariant to positive linear rescaling.
- `ScratchMinMaxScaler`: store `data_min_` and `data_range_`; `inverse_transform(Z)` computes `((Z - lo) / (hi - lo)) * data_range_ + data_min_`.

## Lesson 07 — Categorical Encoding
```python
class FrequencyEncoder:
    def fit(self, values: list[str]) -> "FrequencyEncoder":
        n = max(len(values), 1)
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        self.freqs_ = {k: c / n for k, c in counts.items()}
        return self
    def transform(self, values: list[str]) -> np.ndarray:
        return np.array([[self.freqs_.get(v, 0.0)] for v in values], dtype=np.float64)
```

## Lesson 08 — Feature Engineering & Selection
```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

pipe = make_pipeline(StandardScaler(), SelectKBest(mutual_info_classif, k=5), LogisticRegression(max_iter=500))
```

## Lesson 09 — Data Quality & Leakage Prevention
- Add `if df.duplicated().any(): errors.append(...)` inside `DataContractValidator.validate`.
- On grouped data (`10` rows per entity), `StratifiedKFold` leaks entity fingerprints across folds while `StratifiedGroupKFold` keeps all rows of an entity together.

## Lesson 10 — Imbalanced Datasets
```python
def find_optimal_threshold(y_true, y_prob, fp_cost, fn_cost):
    ths = np.linspace(0.005, 0.995, 199)
    best_t, best_cost = 0.5, float("inf")
    for t in ths:
        preds = (y_prob >= t).astype(int)
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))
        c = fp * fp_cost + fn * fn_cost
        if c < best_cost:
            best_cost, best_t = c, float(t)
    return best_t
```

## Lesson 11 — Business Storytelling
- Model A net savings vs no-model: `45*400 - 120*15 - 5*400 + 50*400 = $34,200` (net outcome `+$14,200`).
- Model B net savings vs no-model: `35*400 - 20*15 - 15*400 + 50*400 = $27,700` (net outcome `+$7,700`). Model A creates `$6,500` higher net savings despite lower precision!
