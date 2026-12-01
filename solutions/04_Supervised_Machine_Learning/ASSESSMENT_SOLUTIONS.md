# Module 04 Assessment Solutions

1. **Normal Equation vs Regularization (15 pts)**:
   - When $n < d$ or features are collinear, $\text{rank}(X) < d$, so $X^\top X$ has zero (or near-zero) eigenvalues and is singular/ill-conditioned. Inversion amplifies small noise along near-null eigenvectors because $\text{Var}(\hat{\beta}_{\text{OLS}}) = \sigma^2 (X^\top X)^{-1}$.
   - Adding $\lambda I$ ($\lambda > 0$) shifts every eigenvalue of $X^\top X$ from $\sigma_k^2$ to $\sigma_k^2 + \lambda > 0$, guaranteeing positive definiteness, unique invertibility, smaller condition number, and shrinkage factor $\frac{\sigma_k^2}{\sigma_k^2 + \lambda}$ along low-variance directions (trading slight bias for large variance reduction).

2. **Logistic & Softmax Gradients (20 pts)**:
   - With $z_i = w^\top x_i$, $\hat{p}_i = \sigma(z_i)$, and $\sigma'(z_i) = \hat{p}_i(1 - \hat{p}_i)$:
     $$\frac{\partial \mathcal{L}_i}{\partial z_i} = -\frac{y_i}{\hat{p}_i}\hat{p}_i(1 - \hat{p}_i) + \frac{1 - y_i}{1 - \hat{p}_i}\hat{p}_i(1 - \hat{p}_i) = \hat{p}_i - y_i.$$
   - By the chain rule over $n$ examples: $\nabla_w \mathcal{L}(w) = \frac{1}{n} X^\top (\hat{p} - y)$.
   - Zero initialization works because binary/softmax cross-entropy is **convex** in $w$ (no hidden symmetry to break, and a unique global minimum up to scaling under separability).

3. **Bias–Variance in Ensembles (20 pts)**:
   - **Bagging / Random Forest** targets **variance** reduction: averaging $B$ trees with pairwise correlation $\rho$ and tree variance $\sigma^2$ yields ensemble variance $\rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$. Subsampling features (`max_features`) at each split prevents one dominant predictor from appearing at every root, lowering $\rho$ while keeping bias low via deep trees.
   - **Gradient Boosting** targets **bias** reduction sequentially: each tree fits the negative gradient (pseudo-residuals) of the loss on the current ensemble prediction $F_{m-1}(x)$. Shallow trees limit interaction variance, learning rate $\eta \in (0, 1]$ shrinks step sizes so later trees correct errors smoothly, and XGBoost adds leaf L2 regularization $\lambda$ and split penalty $\gamma$ to prevent overfitting residuals.

4. **SVM Margins & Kernels (20 pts)**:
   - Soft-margin SVM minimizes $\frac{1}{2}\|w\|^2 + C \sum_{i=1}^n \xi_i$ subject to $y_i(w^\top x_i + b) \ge 1 - \xi_i, \; \xi_i \ge 0$. Large $C$ penalizes margin violations heavily (narrow margin, low bias, higher variance); small $C$ allows more violations for a wider margin (higher bias, lower variance).
   - Expanding $\exp(-\gamma \|x - x'\|^2) = \exp(-\gamma\|x\|^2)\exp(-\gamma\|x'\|^2)\sum_{k=0}^\infty \frac{(2\gamma x^\top x')^k}{k!}$ expresses $K(x, x')$ as an inner product in an infinite-dimensional Hilbert space while only requiring $O(d)$ scalar evaluation per pair in the dual objective.

5. **Coding & Cost-Sensitive Thresholding (25 pts)**:
   ```python
   import numpy as np

   def sigmoid(z: np.ndarray) -> np.ndarray:
       z = np.clip(z, -500.0, 500.0)
       return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

   def ridge_logreg_loss_and_grad(
       theta: np.ndarray, X_b: np.ndarray, y: np.ndarray, lam: float = 0.1
   ) -> tuple[float, np.ndarray]:
       # theta[0] is intercept (unpenalized); theta[1:] are feature weights
       logits = X_b @ theta
       probs = np.clip(sigmoid(logits), 1e-12, 1.0 - 1e-12)
       n = len(y)
       ce = -np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs))
       reg = 0.5 * (lam / n) * float(np.sum(theta[1:] ** 2))
       grad = (X_b.T @ (probs - y)) / n
       grad[1:] += (lam / n) * theta[1:]
       return float(ce + reg), grad

   # Cost-sensitive Bayes optimal threshold for FN cost = 5 * FP cost:
   # Approve/negative when p * C_FN <= (1 - p) * C_FP => tau* = C_FP / (C_FP + C_FN) = 1 / 6 ≈ 0.167
   ```
   Using out-of-fold / validation probabilities, sweep $\tau \in (0, 1)$ to minimize $\text{Cost}(\tau) = \text{FP}(\tau)\cdot C_{\text{FP}} + \text{FN}(\tau)\cdot C_{\text{FN}}$ (the theoretical Bayes-optimal threshold for well-calibrated probabilities is $\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{6} \approx 0.1667$).
