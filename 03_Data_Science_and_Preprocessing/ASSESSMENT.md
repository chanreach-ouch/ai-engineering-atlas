# Module 03 Assessment — Data Science and Data Preprocessing

1. **SQL Window Functions (20 pts)**: Given `transactions(customer_id, tx_date, amount)`, write a SQL query using a CTE and `SUM(...) OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)` to compute a 3-transaction rolling spend per customer without collapsing rows.
2. **Data Leakage Diagnosis (20 pts)**: Explain three distinct ways preprocessing can leak test-set information into training (scaling, target encoding, and oversampling/SMOTE) and show how `sklearn.pipeline.Pipeline` fixes them.
3. **Scaling Choice Under Outliers (20 pts)**: Compare `StandardScaler`, `MinMaxScaler`, and `RobustScaler` on a skewed income distribution containing 2% extreme outliers. Which preserves separation among typical earners, and why?
4. **Imbalanced Metrics (20 pts)**: On a 1.5% fraud dataset, why is 98.5% accuracy misleading? Compare PR-AUC vs ROC-AUC under severe class imbalance.
5. **Coding Task (20 pts)**: Write a NumPy/Pandas out-of-fold safe target encoder or IQR outlier clipper fitted strictly on training indices and applied to test indices.
