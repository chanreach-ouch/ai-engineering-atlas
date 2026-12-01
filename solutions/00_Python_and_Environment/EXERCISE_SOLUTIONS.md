# Module 00 Exercise Solutions

Complete reference solutions for Section 11 exercises across `01`–`09`.

---

## Lesson 01 — Python Fundamentals & Control Flow
```python
from collections import deque

def dedupe_preserve_order(items: list) -> list:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def sliding_window_max(nums: list[float], k: int) -> list[float]:
    if k <= 0 or k > len(nums):
        raise ValueError("Invalid window size k")
    dq = deque()  # stores indices in decreasing value order
    out = []
    for i, val in enumerate(nums):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and nums[dq[-1]] <= val:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out

def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: pair[0])
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged
```

## Lesson 02 — Functions, Scope & Functional Patterns
```python
import functools

def clip_values(xs: list[float], low: float, high: float) -> list[float]:
    return [min(max(x, low), high) for x in xs]

def make_moving_average():
    total, count = 0.0, 0
    def update(x: float) -> float:
        nonlocal total, count
        total += x
        count += 1
        return total / count
    return update

def retry(max_attempts: int = 3):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except RuntimeError:
                    if attempt == max_attempts:
                        raise
        return wrapper
    return decorator
```

## Lesson 03 — OOP for Machine Learning
```python
import numpy as np

# 1. inverse_transform for ScratchStandardScaler
def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
    return np.asarray(Z, dtype=np.float64) * self.scale_ + self.mean_

# 2. ScratchMinMaxScaler
class ScratchMinMaxScaler:
    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range
        self.min_: np.ndarray | None = None
        self.span_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ScratchMinMaxScaler":
        X = np.asarray(X, dtype=np.float64)
        self.min_ = np.min(X, axis=0)
        span = np.max(X, axis=0) - self.min_
        self.span_ = np.where(span == 0.0, 1.0, span)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        lo, hi = self.feature_range
        std = (np.asarray(X, dtype=np.float64) - self.min_) / self.span_
        return std * (hi - lo) + lo

# 3. SequentialPipeline
class SequentialPipeline:
    def __init__(self, steps: list) -> None:
        self.steps = steps

    def fit(self, X: np.ndarray) -> "SequentialPipeline":
        cur = X
        for step in self.steps:
            cur = step.fit_transform(cur)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        cur = X
        for step in self.steps:
            cur = step.transform(cur)
        return cur
```

## Lesson 04 — Iterators, Generators & File Handling
```python
import time

def countdown(n: int):
    while n >= 0:
        yield n
        n -= 1

def moving_window(seq, size: int):
    it = iter(seq)
    win = []
    for _ in range(size):
        win.append(next(it))
    yield tuple(win)
    for item in it:
        win = win[1:] + [item]
        yield tuple(win)

class TimerContext:
    def __enter__(self):
        self._t0 = time.perf_counter()
        self.elapsed = 0.0
        return self
    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self._t0
        return False
```

## Lesson 05 — Type Hints, Testing & Debugging
```python
def safe_divide(a: float, b: float) -> float:
    if b == 0.0:
        raise ZeroDivisionError("Denominator b cannot be zero.")
    return a / b

def stable_log_softmax(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    m = np.max(z_arr)
    shifted = z_arr - m
    return shifted - np.log(np.sum(np.exp(shifted)))

def verify_norm_axioms(norm_fn) -> None:
    u = np.array([3.0, -4.0])
    v = np.array([1.0, 2.0])
    assert norm_fn(u) >= 0.0
    assert norm_fn(np.zeros_like(u)) == 0.0
    assert np.isclose(norm_fn(-2.5 * u), 2.5 * norm_fn(u))
    assert norm_fn(u + v) <= norm_fn(u) + norm_fn(v) + 1e-12
```

## Lesson 06 — NumPy Arrays, Broadcasting & Vectorization
```python
def row_standardize(M: np.ndarray) -> np.ndarray:
    mean = np.mean(M, axis=1, keepdims=True)
    std = np.std(M, axis=1, keepdims=True)
    return (M - mean) / np.where(std == 0.0, 1.0, std)

def batch_softmax(Z: np.ndarray) -> np.ndarray:
    shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def nearest_centroids(P: np.ndarray, C: np.ndarray) -> np.ndarray:
    dists_sq = np.sum((P[:, None, :] - C[None, :, :]) ** 2, axis=2)
    return np.argmin(dists_sq, axis=1)
```

## Lesson 07 — Pandas DataFrames
```python
def category_profit_summary(df):
    return (
        df.assign(profit_margin=df["profit_usd"] / df["revenue_usd"])
        .groupby("category", as_index=False)
        .agg(total_profit=("profit_usd", "sum"), mean_margin=("profit_margin", "mean"))
        .sort_values("total_profit", ascending=False)
    )

def impute_discount_by_category(df):
    return df["discount_pct"].fillna(df.groupby("category")["discount_pct"].transform("median"))
```

## Lesson 08 — Visualization
Use `df["region"].fillna("Unknown").value_counts().plot(kind="barh")`, `sns.kdeplot(np.log1p(df.loc[df["discount_pct"] == 0, "revenue_usd"]))`, and loop over `[0.2*h, h, 3.0*h]` to compare KDE curves.

## Lesson 09 — Performance
```python
# np.linalg.norm(X_bench, axis=1) is ~10-40x faster than [np.linalg.norm(r) for r in X_bench]
# Vectorized np.select replaces row-wise df.apply(axis=1) cleanly.
```
