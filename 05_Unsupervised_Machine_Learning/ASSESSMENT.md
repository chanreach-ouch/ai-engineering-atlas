# Module 05 Assessment — Unsupervised Machine Learning

1. **K-Means vs GMM (20 pts)**: Explain why K-Means struggles on elongated, overlapping elliptical clusters of unequal variance while Gaussian Mixture Models (EM) handle them cleanly.
2. **PCA via SVD vs Eigendecomposition (20 pts)**: Show mathematically how $X_c = U \Sigma V^\top$ relates to the eigendecomposition of the covariance matrix $\frac{1}{n-1} X_c^\top X_c$, and explain why SVD is preferred numerically.
3. **DBSCAN Parameters & Limitations (20 pts)**: Explain `eps` and `min_samples`, define core/border/noise points, and explain why DBSCAN struggles with varying-density clusters compared to HDBSCAN.
4. **t-SNE Interpretation Traps (20 pts)**: Give two common misinterpretations of t-SNE plots (cluster sizes and inter-cluster distances) and explain why t-SNE cannot transform unseen test points out-of-the-box.
5. **Anomaly Detection Evaluation (20 pts)**: When ground-truth anomaly labels are scarce, how do you validate an Isolation Forest or LOF detector without fooling yourself?
