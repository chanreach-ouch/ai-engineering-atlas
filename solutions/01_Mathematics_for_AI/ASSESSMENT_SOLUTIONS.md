# Module 01 Assessment Solutions

---

## Part A — Conceptual & Mathematical Derivations

1. **Norms & Geometry**:
   By the Cauchy-Schwarz inequality, for any $u, v \in \mathbb{R}^d$, $|u^\top v| \le \|u\|_2 \|v\|_2$. Dividing both sides by $\|u\|_2 \|v\|_2 > 0$ yields:
   $$-1 \le \frac{u^\top v}{\|u\|_2 \|v\|_2} = \cos\theta \le 1$$
   Equality holds ($|\cos\theta| = 1$) if and only if $u$ and $v$ are linearly dependent ($v = \alpha u$ for some scalar $\alpha \neq 0$): $\cos\theta = +1$ when $\alpha > 0$ (same direction) and $\cos\theta = -1$ when $\alpha < 0$ (opposite direction).

2. **Rank, Null Space & Conditioning**:
   - By the Rank-Nullity Theorem, $\operatorname{rank}(A) + \dim(\mathcal{N}(A)) = n = 10$, so $\dim(\mathcal{N}(A)) = 10 - 8 = 2$.
   - Forming the normal equations squares the condition number: $\kappa(A^\top A) = \kappa(A)^2 = 10^{12}$. In IEEE-754 `float64` (~16 decimal digits of precision), roughly 12 digits are lost, leaving severe rounding error.
   - Instead, solve via **QR factorization** ($A = QR \implies Rw = Q^\top y$, keeping condition number $\kappa(A)$) or **SVD** (pseudoinverse $w = V \Sigma^+ U^\top y$, which also handles rank deficiency cleanly).

3. **Eigendecomposition vs. SVD**:
   - Eigendecomposition $A = P \Lambda P^{-1}$ requires $A$ to be square ($n \times n$) and diagonalizable (non-defective). Rectangular matrices $X \in \mathbb{R}^{m \times n}$ ($m \neq n$) do not even have eigenvectors in a single space.
   - SVD $X = U \Sigma V^\top$ exists for **every** real or complex matrix of any shape.
   - For centered $X$, the sample covariance matrix is $C = \frac{1}{m-1} X^\top X = \frac{1}{m-1} V \Sigma^\top \Sigma V^\top = V \left(\frac{\Sigma^2}{m-1}\right) V^\top$. Thus, the columns of $V$ (right singular vectors of $X$) are orthonormal eigenvectors of $C$, and the eigenvalues of $C$ are $\lambda_i = \frac{\sigma_i^2}{m-1}$.

4. **Jacobian & Backpropagation**:
   Using the multivariable chain rule:
   - $\frac{\partial L}{\partial b} = g \in \mathbb{R}^m$ (since $\frac{\partial z}{\partial b} = I_m$).
   - $\frac{\partial L}{\partial x} = W^\top g \in \mathbb{R}^d$ (since $\frac{\partial z}{\partial x} = W$, so $(g^\top W)^\top = W^\top g$).
   - $\frac{\partial L}{\partial W} = g x^\top \in \mathbb{R}^{m \times d}$ (elementwise $\frac{\partial L}{\partial W_{ij}} = g_i x_j$).

5. **Hessian, Convexity & Adam Bias Correction**:
   - (a) Because the Hessian has both positive ($3.2, 1.1$) and negative ($-0.4$) eigenvalues, $x^*$ is a **strict saddle point**. Near $x^*$, $\|\nabla f(x)\| \approx 0$, so first-order gradient descent takes tiny steps along flat directions and moves very slowly along the negative-curvature escape direction unless perturbed or accelerated.
   - (b) $m_0 = 0$ and $v_0 = 0$, so without bias correction $\mathbb{E}[m_1] = (1-\beta_1)\mathbb{E}[g_1]$ and $\mathbb{E}[v_1] = (1-\beta_2)\mathbb{E}[g_1^2]$ are heavily shrunk toward zero (especially for $\beta_2 = 0.999$, where $1 - \beta_2 = 0.001$). Dividing by $(1 - \beta_1^t)$ and $(1 - \beta_2^t)$ yields unbiased estimators of the first and second raw moments at every step $t$.

---

## Part B — Coding Solutions

```python
import numpy as np


def modified_gram_schmidt(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute thin QR factorization A = Q @ R via Modified Gram-Schmidt."""
    A = np.asarray(A, dtype=np.float64)
    m, n = A.shape
    Q = A.copy()
    R = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        R[k, k] = np.linalg.norm(Q[:, k])
        if R[k, k] < 1e-14:
            raise ValueError(f"Column {k} is linearly dependent.")
        Q[:, k] /= R[k, k]
        for j in range(k + 1, n):
            R[k, j] = Q[:, k] @ Q[:, j]
            Q[:, j] -= R[k, j] * Q[:, k]
    return Q, R


def low_rank_approx(A: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Compute best rank-k Frobenius approximation and retained squared-energy ratio."""
    A = np.asarray(A, dtype=np.float64)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    k = min(k, len(s))
    A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
    total_energy = float(np.sum(s ** 2))
    retained = float(np.sum(s[:k] ** 2) / total_energy) if total_energy > 0 else 1.0
    return A_k, retained


def numerical_gradient(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient for scalar function f(x)."""
    x = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        x_pos = x.copy()
        x_neg = x.copy()
        x_pos[idx] += eps
        x_neg[idx] -= eps
        grad[idx] = (f(x_pos) - f(x_neg)) / (2.0 * eps)
    return grad


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax along the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse
```

### Verification Script
```python
rng = np.random.default_rng(42)

# Task 6
A = rng.normal(size=(20, 6))
Q, R = modified_gram_schmidt(A)
assert np.linalg.norm(Q.T @ Q - np.eye(6)) < 1e-10
assert np.linalg.norm(Q @ R - A) < 1e-10

# Task 7
A_k, ratio = low_rank_approx(A, 3)
assert A_k.shape == A.shape and 0.0 < ratio <= 1.0

# Task 8
X = rng.normal(size=(30, 5))
y = rng.normal(size=(30,))
w = rng.normal(size=(5,))
lam = 0.1
f_ridge = lambda v: 0.5 * np.sum((X @ v - y) ** 2) + 0.5 * lam * np.sum(v ** 2)
g_ana = X.T @ (X @ w - y) + lam * w
g_num = numerical_gradient(f_ridge, w)
rel_err = np.linalg.norm(g_ana - g_num) / (np.linalg.norm(g_ana) + np.linalg.norm(g_num))
assert rel_err < 1e-7

# Task 9
ls = log_softmax(np.array([1000.0, 1001.0, 999.0]))
assert np.all(np.isfinite(ls)) and np.isclose(np.sum(np.exp(ls)), 1.0)
```

---

## Part C — Mini-Project Evaluation Rubric
- **10 pts**: Pure-NumPy optimizers (`SGD`, `MomentumSGD`, `RMSProp`, `Adam`), `StepLR`, `CosineAnnealingLR`, and `clip_grad_norm` follow a clean unified API (`step`, `zero_grad` / parameter update) with zero third-party optimizer calls.
- **5 pts**: Rosenbrock 2D contour plot clearly shows trajectory differences (vanilla SGD stalling in the curved valley vs. Momentum/Adam reaching near $(1, 1)$).
- **5 pts**: Logistic regression benchmark confirms monotonic/stable loss decrease and close agreement with `scipy.optimize.minimize(..., method="L-BFGS-B")`.
