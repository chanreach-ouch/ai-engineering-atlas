# Module 03 Assessment Solutions

1. **SQL 3-Transaction Rolling Spend**:
   ```sql
   WITH ordered_tx AS (
       SELECT customer_id, tx_date, amount
       FROM transactions
   )
   SELECT
       customer_id,
       tx_date,
       amount,
       SUM(amount) OVER (
           PARTITION BY customer_id
           ORDER BY tx_date
           ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
       ) AS rolling_3tx_spend
   FROM ordered_tx;
   ```
2. **Three Leakage Channels**:
   - *Global scaling/imputation*: Computing mean/std/median on `X` before `train_test_split` leaks test distribution moments into training normalization.
   - *Naive target encoding*: Computing category target means across all rows leaks test labels `y_test` directly into features. Fix: fit on train fold only (or out-of-fold K-fold encoding with smoothing).
   - *Oversampling before CV*: Running SMOTE before cross-validation creates synthetic neighbors shared across train/val folds. Fix: oversample *only* inside each training fold.
3. **Scaling Under Outliers**: `RobustScaler` uses median and IQR ($Q_3 - Q_1$), which have a 25–50% breakdown point; `MinMaxScaler` compresses 98% of normal points into a tiny `[0, 0.01]` sliver when one extreme outlier sets `max`, and `StandardScaler` inflates $\sigma$ heavily.
4. **Imbalanced Metrics**: Predicting all-zero achieves 98.5% accuracy with 0% fraud recall. ROC-AUC uses `FPR = FP / (FP + TN)`, where huge `TN` masks large false-positive spikes; PR-AUC focuses directly on `Precision = TP / (TP + FP)` and `Recall = TP / (TP + FN)` of the positive minority class.
5. **IQR Clipper**:
   ```python
   def fit_clip_iqr(X_train, X_test, k=1.5):
       q1 = np.percentile(X_train, 25, axis=0)
       q3 = np.percentile(X_train, 75, axis=0)
       iqr = q3 - q1
       lo, hi = q1 - k * iqr, q3 + k * iqr
       return np.clip(X_train, lo, hi), np.clip(X_test, lo, hi)
   ```
