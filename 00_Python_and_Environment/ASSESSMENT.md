# Module 00 Assessment — Python and Development Environment

Complete this assessment independently after finishing Lessons 01–10. Check your work against [Assessment Solutions](../solutions/00_Python_and_Environment/ASSESSMENT_SOLUTIONS.md).

## Part A — Conceptual & Engineering Questions (40 points)
1. **Mutability & Default Arguments (8 pts)**: Why is `def append_item(x, bucket=[]):` a classic Python bug? Show how to fix it safely.
2. **Views vs Copies in NumPy (8 pts)**: Explain the difference between basic slicing (`arr[1:4]`) and fancy/boolean indexing (`arr[arr > 0]`) in NumPy with respect to memory sharing.
3. **Broadcasting Rules (8 pts)**: Given array `A` of shape `(64, 1, 128)` and `B` of shape `(128,)`, are they broadcast-compatible? What is the output shape? What about `(64, 32)` and `(32,)`?
4. **Generators vs Lists (8 pts)**: When loading a 4 GB log file for NLP preprocessing on a 16 GB laptop, why does a generator pipeline outperform returning a `list` of lines?
5. **Pandas Chained Indexing (8 pts)**: Why can `df[df["region"] == "Phnom Penh"]["revenue_usd"] = 0` fail silently or trigger `SettingWithCopyWarning`, and what is the correct syntax?

## Part B — Coding & Debugging Tasks (40 points)
6. **Vectorized Pairwise Euclidean Distance (15 pts)**: Given `X` of shape `(n, d)` and `Y` of shape `(m, d)`, write a vectorized NumPy function returning the `(n, m)` distance matrix without explicit Python loops, avoiding negative numerical drift under `sqrt`.
7. **Robust CSV Summary Function (15 pts)**: Write a type-annotated function `summarize_sales(df: pd.DataFrame) -> pd.DataFrame` that computes order count, total revenue, mean order value, and return rate by `region`, raising `ValueError` if required columns are missing.
8. **Pytest Unit Test (10 pts)**: Write two `pytest` tests verifying your distance function against `scipy.spatial.distance.cdist` and verifying the `ValueError` guard on missing columns.

## Part C — Mini-Project Check (20 points)
9. Ensure `10_Mini_Project_Business_EDA.ipynb` produces at least 3 business insights backed by grouped aggregations and properly labeled Matplotlib/Seaborn figures.
