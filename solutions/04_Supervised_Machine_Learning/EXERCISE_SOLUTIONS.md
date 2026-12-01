# Module 04 Exercise Solutions

Complete reference solutions for Section 11 exercises across Lessons `01`–`17`.

## Lesson 01 — Simple Linear Regression
1. **Zero-intercept OLS**: Setting $\frac{d}{dw_1}\sum_{i=1}^n(y_i - w_1 x_i)^2 = 0$ gives $w_1 = \frac{\sum x_i y_i}{\sum x_i^2} = \frac{1(3)+2(5)+3(8)}{1^2+2^2+3^2} = \frac{37}{14} \approx 2.643$, yielding $\text{MSE} \approx 0.0952$ (higher than `0.0556` with intercept).
2. **Huber Linear Regression**:
   ```python
   def huber_linear_fit(x: np.ndarray, y: np.ndarray, delta: float = 1.5, lr: float = 0.05, n_iters: int = 800):
       x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
       w1, w0 = 0.0, 0.0
       for _ in range(n_iters):
           r = (w1 * x + w0) - y
           grad_r = np.where(np.abs(r) <= delta, r, delta * np.sign(r))
           w1 -= lr * float(np.mean(grad_r * x))
           w0 -= lr * float(np.mean(grad_r))
       return w1, w0
   ```
3. **Bootstrap 95% Slope CI**:
   ```python
   def bootstrap_slope_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 500, seed: int = 42):
       rng = np.random.default_rng(seed)
       x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
       slopes = []
       for _ in range(n_boot):
           idx = rng.integers(0, len(x), size=len(x))
           xb, yb = x[idx], y[idx]
           denom = np.sum((xb - xb.mean()) ** 2)
           if denom > 1e-12:
               slopes.append(np.sum((xb - xb.mean()) * (yb - yb.mean())) / denom)
       return tuple(np.percentile(slopes, [2.5, 97.5]))
   ```

## Lesson 02 — Multiple Linear Regression & Normal Equation
1. **Adjusted $R^2$**:
   ```python
   def adjusted_r2(r2: float, n: int, d: int) -> float:
       return 1.0 - (1.0 - r2) * (n - 1) / (n - d - 1)
   ```
   Since $\frac{n-1}{n-d-1} > 1$ for $d \ge 1$, Adjusted $R^2 < R^2$ whenever $R^2 < 1$.
2. **VIF Computation**:
   ```python
   from sklearn.linear_model import LinearRegression

   def compute_vifs(X: np.ndarray) -> np.ndarray:
       vifs = np.zeros(X.shape[1])
       for j in range(X.shape[1]):
           others = np.delete(X, j, axis=1)
           r2_j = LinearRegression().fit(others, X[:, j]).score(others, X[:, j])
           vifs[j] = 1.0 / max(1.0 - r2_j, 1e-10)
       return vifs
   ```
3. **Ill-conditioned Comparison**: Forming `X.T @ X` squares $\kappa(X) \approx 10^8$ to $10^{16}$ (beyond float64 machine precision), yielding huge $\|\hat{w} - w_{\text{true}}\|_2$ under `normal_eq`, whereas `lstsq` (SVD) works directly on $\kappa(X)$ and stays far more accurate.

## Lesson 03 — Polynomial Regression
1. **Feature Count**:
   ```python
   import math

   def poly_feature_count(d: int, p: int) -> int:
       return math.comb(d + p, p) - 1
   ```
   For $d=4, p=3$: $\binom{7}{3} - 1 = 35 - 1 = 34$.
2. **CV Degree Selection**: Loop `deg in range(1, 9)`, evaluate `-cross_val_score(make_pipeline(PolynomialFeatures(deg, include_bias=False), StandardScaler(), LinearRegression()), X_tr, y_tr, cv=5, scoring="neg_root_mean_squared_error").mean()`, and pick `argmin`.
3. **Ridge Stabilization**: Replacing `LinearRegression()` with `Ridge(alpha=1.0)` inside the degree-12 pipeline damps oscillating high-order polynomial weights and cuts test RMSE sharply.

## Lesson 04 — Ridge, Lasso, & Elastic Net Regression
1. **Hand Ridge Calculation**: With $X^\top X = 2, X^\top \tilde{y} = 4, n = 2$: $w(\alpha) = \frac{4}{2 + 2\alpha} = \frac{2}{1 + \alpha}$, giving $2.0$ ($\alpha=0$), $4/3 \approx 1.333$ ($\alpha=0.5$), and $2/3 \approx 0.667$ ($\alpha=2.0$).
2. **Ridge Gradient Descent**:
   ```python
   def ridge_gd(X: np.ndarray, y: np.ndarray, alpha: float = 0.1, lr: float = 0.05, n_iters: int = 800):
       xm, ym = X.mean(axis=0), float(y.mean())
       Xc, yc = X - xm, y - ym
       w = np.zeros(X.shape[1])
       n = X.shape[0]
       for _ in range(n_iters):
           grad = (Xc.T @ (Xc @ w - yc)) / n + alpha * w
           w -= lr * grad
       return w, float(ym - xm @ w)
   ```
3. **Correlation Stability**: On strongly correlated active variables, Lasso picks one arbitrarily per bootstrap resample (high selection variance), whereas Elastic Net retains correlated pairs with balanced weights.

## Lesson 05 — Logistic Regression
1. **Logit Conversion**:
   ```python
   def logit_to_prob_and_odds(z: float) -> tuple[float, float]:
       p = 1.0 / (1.0 + np.exp(-z))
       return float(p), float(p / (1.0 - p))
   ```
   At $z = 1.386$: odds $= e^{1.386} \approx 4.0$, $p = \frac{4}{5} = 0.80$.
2. **Early Stopping**: Track `prev_w = self.coef_.copy()`; stop when `np.max(np.abs(self.coef_ - prev_w)) < tol`.
3. **Tuning `C` via CV LogLoss**: Loop `C in [0.01, 0.1, 1.0, 10.0, 100.0]`, run `cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)), X_bc_tr, y_bc_tr, cv=5, scoring="neg_log_loss")`, pick highest mean score.

## Lesson 06 — Softmax Regression
1. **Shift Invariance**: For `[3, 1, 1]` and `[103, 101, 101]`, subtracting `max(z)` gives `[0, -2, -2]`, so $p = \frac{[1, e^{-2}, e^{-2}]}{1 + 2e^{-2}} \approx [0.787, 0.106, 0.106]$.
2. **Temperature Softmax**:
   ```python
   def softmax_temperature(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
       scaled = np.asarray(z, float) / temperature
       scaled -= np.max(scaled, axis=-1, keepdims=True)
       ex = np.exp(scaled)
       return ex / np.sum(ex, axis=-1, keepdims=True)
   ```
3. **Multinomial vs OvR**: Multinomial `LogisticRegression` yields lower LogLoss than `OneVsRestClassifier(LogisticRegression())` on `load_digits` because logits are jointly normalized under one cross-entropy objective.

## Lesson 07 — K-Nearest Neighbors
1. **Max-$k$ Degeneracy**: When $k = n_{\text{train}}$, every query's neighborhood is the entire training set, so uniform majority vote always returns the global training majority class.
2. **Cosine Distance Matrix**:
   ```python
   def cosine_distance_matrix(X_query: np.ndarray, X_train: np.ndarray) -> np.ndarray:
       qn = X_query / np.maximum(np.linalg.norm(X_query, axis=1, keepdims=True), 1e-12)
       tn = X_train / np.maximum(np.linalg.norm(X_train, axis=1, keepdims=True), 1e-12)
       return 1.0 - qn @ tn.T
   ```
3. **CV Grid over $k$ & Metric**: Evaluate `make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, metric=m))` across odd $k \in \{1..21\}$ and `metric in ["euclidean", "manhattan"]` via 5-fold CV.

## Lesson 08 — Naive Bayes Classifiers
1. **Quadratic Boundary**: $\log P(x \mid y=c)$ has quadratic term $-\frac{1}{2}\sum_j \frac{x_j^2}{\sigma_{cj}^2}$. When variances differ across classes ($\sigma_{0j}^2 \neq \sigma_{1j}^2$), $x_j^2$ terms do not cancel in the log-odds difference, yielding a quadratic decision surface.
2. **Bernoulli Naive Bayes**:
   ```python
   class ScratchBernoulliNB:
       def __init__(self, alpha: float = 1.0):
           self.alpha = alpha
       def fit(self, X: np.ndarray, y: np.ndarray):
           self.classes_ = np.unique(y)
           self.log_priors_ = np.array([np.log(np.mean(y == c)) for c in self.classes_])
           self.probs_ = np.array([
               (X[y == c].sum(axis=0) + self.alpha) / (np.sum(y == c) + 2.0 * self.alpha)
               for c in self.classes_
           ])
           return self
       def predict_proba(self, X: np.ndarray) -> np.ndarray:
           lp = np.log(self.probs_)
           l1p = np.log(1.0 - self.probs_)
           jll = X @ lp.T + (1.0 - X) @ l1p.T + self.log_priors_
           m = jll.max(axis=1, keepdims=True)
           p = np.exp(jll - m)
           return p / p.sum(axis=1, keepdims=True)
   ```
3. **Duplicate Feature Degradation**: Duplicating an informative feature counts its log-likelihood twice in Naive Bayes, inflating log-loss even if classification accuracy stays similar; Logistic Regression splits the weight between the duplicates cleanly.

## Lesson 09 — Decision Trees (Classification)
1. **Gini & Entropy**:
   ```python
   def gini_and_entropy(counts: list[int]) -> tuple[float, float]:
       p = np.array(counts, float) / sum(counts)
       gini = float(1.0 - np.sum(p ** 2))
       nz = p[p > 0]
       ent = float(-np.sum(nz * np.log2(nz)))
       return gini, ent
   ```
   For `[8, 2]` ($p=[0.8, 0.2]$): Gini $= 1 - (0.64 + 0.04) = 0.32$; Entropy $= -0.8\log_2(0.8) - 0.2\log_2(0.2) \approx 0.7219$ bits.
2. **`min_samples_leaf` Guard**: Inside `_best_split`, skip any index `i` where `i + 1 < min_samples_leaf` or `n - i - 1 < min_samples_leaf`.
3. **Gini vs Entropy CV**: On `load_breast_cancer`, both criteria deliver nearly identical 5-fold CV accuracies across depths `2..8`.

## Lesson 10 — Decision Trees (Regression)
1. **Variance Reduction via Averaging**: A single tree has high variance on `load_diabetes` (`n=353` training points); averaging 100 decorrelated bootstrap trees smooths staircase discontinuities and slashes variance.
2. **MAE Impurity**:
   ```python
   def mae_impurity(y: np.ndarray) -> float:
       med = np.median(y)
       return float(np.sum(np.abs(y - med)))
   ```
3. **CV `ccp_alpha` Tuning**: Compute `cost_complexity_pruning_path(Xd_tr, yd_tr)` and select `alpha` minimizing 5-fold CV RMSE.

## Lesson 11 — Random Forest & Extra Trees
1. **OOB Fraction**: Each draw picks a specific row with probability $1/n$, so it avoids all $n$ draws with probability $(1 - 1/n)^n \to e^{-1} \approx 0.3679$.
2. **OOB ROC-AUC**: Fit `rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42).fit(Xb_tr, yb_tr)`, then `roc_auc_score(yb_tr, rf.oob_decision_function_[:, 1])`.
3. **Extra-Trees Random Threshold**:
   ```python
   def random_threshold_split(x_col: np.ndarray, y: np.ndarray, rng: np.random.Generator):
       lo, hi = float(x_col.min()), float(x_col.max())
       if lo >= hi:
           return None, 0.0
       t = float(rng.uniform(lo, hi))
       m = x_col <= t
       if not m.any() or m.all():
           return None, 0.0
       def gini(arr):
           _, c = np.unique(arr, return_counts=True)
           p = c / len(arr)
           return 1.0 - float(np.sum(p ** 2))
       gain = gini(y) - (m.mean() * gini(y[m]) + (~m).mean() * gini(y[~m]))
       return t, gain
   ```

## Lesson 12 — Support Vector Machines (Maximum Margin)
1. **Margin Width**:
   ```python
   def margin_width(w: np.ndarray) -> float:
       return float(2.0 / np.linalg.norm(w))
   ```
   For $w = [3, -4]^\top$, $\|w\|_2 = 5 \implies \text{width} = \frac{2}{5} = 0.4$.
2. **Support Vector Sufficiency**: Refitting `SVC(kernel='linear', C=1.0)` on `X_tr_s[sk_svc.support_]` yields identical `coef_` and `intercept_` up to numerical tolerance because KKT complementary slackness sets $\alpha_i = 0$ for all non-support vectors.
3. **$C$ Sweep**: As $C$ grows from `0.005` to `50.0`, margin width shrinks and support vector count decreases.

## Lesson 13 — Kernel SVM & SVR
1. **RBF Value**: $K([1,2], [1,4]) = \exp(-0.25 \cdot (0^2 + 2^2)) = \exp(-1.0) \approx 0.3679$.
2. **Polynomial Kernel**:
   ```python
   def poly_kernel(A: np.ndarray, B: np.ndarray, gamma: float = 1.0, coef0: float = 1.0, degree: int = 3) -> np.ndarray:
       return (gamma * (A @ B.T) + coef0) ** degree
   ```
3. **SVR $\varepsilon$ vs Support Vectors**: Larger $\varepsilon$ widens the penalty-free tube, steadily reducing `len(svr.support_)` while risking underfitting if $\varepsilon$ exceeds signal scale.

## Lesson 14 — Bagging & AdaBoost
1. **AdaBoost Alpha**:
   ```python
   def adaboost_alpha(err: float) -> float:
       return 0.5 * float(np.log((1.0 - err) / err))
   ```
   Values: `0.1 -> 1.0986`, `0.25 -> 0.5493`, `0.5 -> 0.0`.
2. **Scratch Bagging**: Sample `idx = rng.integers(0, n, size=n)` $B$ times, fit `DecisionTreeClassifier()` on `(X[idx], y[idx])`, average `predict_proba(X_test)` across all $B$ trees.
3. **Shrinkage vs Rounds**: Lower `learning_rate` (e.g. `0.2`) paired with larger `n_estimators` (`200`) consistently beats aggressive `learning_rate=1.0`.

## Lesson 15 — Gradient Boosting Machines
1. **Initial Constant $F_0$**: Setting $\frac{d}{dc}\sum \frac{1}{2}(y_i - c)^2 = 0$ yields $c^* = \bar{y}$. Setting $\frac{d}{dc}\sum [y_i c - \log(1 + e^c)] = 0$ yields $\sigma(c^*) = \bar{y} \implies c^* = \ln\frac{\bar{y}}{1 - \bar{y}}$.
2. **MAE Pseudo-Residuals**:
   ```python
   def mae_pseudo_residuals(y: np.ndarray, F: np.ndarray) -> np.ndarray:
       return np.sign(y - F)
   ```
   (Plus updating each leaf prediction to `np.median(y[mask] - F[mask])`.)
3. **Subsample Sweep**: `subsample=0.7`–`0.85` typically reduces CV RMSE vs `1.0` while running ~20% faster per tree.

## Lesson 16 — XGBoost, LightGBM, & CatBoost
1. **XGBoost Gain Formula**:
   ```python
   def xgboost_split_gain(G_L: float, H_L: float, G_R: float, H_R: float, lam: float = 1.0, gamma: float = 0.0) -> float:
       G, H = G_L + G_R, H_L + H_R
       return 0.5 * ((G_L**2)/(H_L+lam) + (G_R**2)/(H_R+lam) - (G**2)/(H+lam)) - gamma
   ```
   For $(-2, 1)$ and $(+1, 1)$ with $\lambda=1, \gamma=0.2$: $\frac{1}{2}\left[\frac{4}{2} + \frac{1}{2} - \frac{1}{3}\right] - 0.2 = \frac{1}{2}(2.1667) - 0.2 \approx 0.8833$.
2. **`colsample_bytree`**: Draw `feat_idx = rng.choice(d, size=int(colsample * d), replace=False)` per tree and pass only those columns (or restrict `_best_split` to `feat_idx`).
3. **`HistGradientBoostingClassifier` Tuning**: Tune `learning_rate=0.05`, `max_leaf_nodes=15`–`31`, `l2_regularization=1.0`–`5.0` via `GridSearchCV`.

## Lesson 17 — Voting & Stacking Ensembles
1. **Hard vs Soft Voting**:
   ```python
   def hard_vs_soft_vote(probs: list[float], threshold: float = 0.5) -> tuple[int, int]:
       hard = int(np.mean([p >= threshold for p in probs]) >= 0.5)
       soft = int(np.mean(probs) >= threshold)
       return hard, soft
   ```
   For `[0.35, 0.45, 0.85]`: Hard vote is `[0, 0, 1] -> 0`, Soft average is `0.55 >= 0.5 -> 1`.
2. **Passthrough Stacking**: Concatenate `np.hstack([oof, X_scaled])` (fit `StandardScaler` inside each fold for clean meta-regularization).
3. **Stacking Regressor**: Use `StackingRegressor(estimators=[("ridge", Ridge(1.0)), ("rf", RandomForestRegressor(...)), ("hgb", HistGradientBoostingRegressor(...))], final_estimator=Ridge(1.0), cv=5)` on `load_diabetes`.
