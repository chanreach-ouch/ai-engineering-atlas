# Module 01 Exercise Solutions

Complete reference solutions for Section 11 exercises across Lessons `01`–`14`.

---

## Lesson 01 — Scalars, Vectors, Matrices, and Tensors

```python
import numpy as np


def tensor_stats(T: np.ndarray) -> dict:
    T = np.asarray(T)
    T_flat = T.astype(np.float64).ravel()
    frob = float(np.sqrt(np.einsum("i,i->", T_flat, T_flat)))
    return {
        "ndim": T.ndim,
        "shape": T.shape,
        "size": T.size,
        "is_c_contiguous": T.flags["C_CONTIGUOUS"],
        "frobenius_norm": frob,
    }


def hwc_batch_to_chw(imgs: np.ndarray) -> np.ndarray:
    return np.transpose(imgs, (0, 3, 1, 2))


def bilinear_einsum(x: np.ndarray, W: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.einsum("bi,kij,bj->bk", x, W, y)
```

---

## Lesson 02 — Vector Operations, Dot Products, and Norms

```python
def manhattan_vs_euclidean(u: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(u, dtype=np.float64) - np.asarray(v, dtype=np.float64)
    l1 = float(np.sum(np.abs(diff)))
    l2 = float(np.sqrt(np.sum(diff ** 2)))
    return l1, l2


def safe_l2_norm(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    m = float(np.max(np.abs(x)))
    if m == 0.0:
        return 0.0
    return float(m * np.sqrt(np.sum((x / m) ** 2)))


def pairwise_cosine_similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    na = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    nb = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return np.clip((A / na) @ (B / nb).T, -1.0, 1.0)
```

---

## Lesson 03 — Matrix Multiplication and Linear Transformations

```python
import time


def scale_then_rotate(sx: float, sy: float, theta_deg: float) -> np.ndarray:
    th = np.deg2rad(theta_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    S = np.array([[sx, 0.0], [0.0, sy]], dtype=np.float64)
    return R @ S


def compare_chain_order(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    res_left = (A @ B) @ C
    t_left = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_opt = np.linalg.multi_dot([A, B, C])
    t_opt = time.perf_counter() - t0
    np.testing.assert_allclose(res_left, res_opt, atol=1e-10)
    return res_opt, t_left, t_opt


def affine_2d(theta_rad: float, tx: float, ty: float) -> np.ndarray:
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
```

---

## Lesson 04 — Linear Independence, Rank, and Orthogonality

```python
def are_orthonormal(Q: np.ndarray, tol: float = 1e-10) -> bool:
    Q = np.asarray(Q, dtype=np.float64)
    k = Q.shape[1]
    return bool(np.linalg.norm(Q.T @ Q - np.eye(k), ord="fro") < tol)


def qr_least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    Q, R = np.linalg.qr(A, mode="reduced")
    rhs = Q.T @ b
    n = R.shape[0]
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        x[i] = (rhs[i] - np.dot(R[i, i + 1 :], x[i + 1 :])) / R[i, i]
    return x


def project_onto_subspace(y: np.ndarray, B: np.ndarray) -> np.ndarray:
    B = np.asarray(B, dtype=np.float64).copy()
    _, k = B.shape
    for i in range(k):
        B[:, i] /= np.linalg.norm(B[:, i])
        for j in range(i + 1, k):
            B[:, j] -= (B[:, i] @ B[:, j]) * B[:, i]
    return B @ (B.T @ y)
```

---

## Lesson 05 — Determinants, Inverses, and Linear Systems

```python
from scipy.linalg import cho_factor, cho_solve


def det_3x3(A: np.ndarray) -> float:
    A = np.asarray(A, dtype=np.float64)
    a, b, c = A[0]
    d, e, f = A[1]
    g, h, i = A[2]
    return float(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g))


def solve_ridge_cholesky(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    c_fac = cho_factor(A)
    return cho_solve(c_fac, X.T @ y)


def gaussian_log_likelihood(X: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    Sigma = np.asarray(Sigma, dtype=np.float64)
    d = X.shape[1]
    diff = X - mu
    sign, logdet = np.linalg.slogdet(Sigma)
    if sign <= 0:
        raise ValueError("Covariance matrix must be strictly positive definite.")
    solved = np.linalg.solve(Sigma, diff.T).T
    quad = np.sum(diff * solved, axis=1)
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + quad)
```

---

## Lesson 06 — Eigenvalues, Eigenvectors, and Eigendecomposition

```python
def matrix_power_via_eig(A_sym: np.ndarray, k: int) -> np.ndarray:
    evals, Q = np.linalg.eigh(A_sym)
    return (Q * (evals ** k)) @ Q.T


def inverse_iteration(A: np.ndarray, shift: float, n_iter: int = 50) -> tuple[float, np.ndarray]:
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    M = A - shift * np.eye(n)
    v = np.random.default_rng(42).normal(size=n)
    v /= np.linalg.norm(v)
    for _ in range(n_iter):
        w = np.linalg.solve(M, v)
        v = w / np.linalg.norm(w)
    lam = float(v @ (A @ v))
    return lam, v


class ScratchPCA:
    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ScratchPCA":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        cov = (Xc.T @ Xc) / (X.shape[0] - 1)
        evals, evecs = np.linalg.eigh(cov)
        idx = np.argsort(evals)[::-1][: self.n_components]
        self.explained_variance_ = evals[idx]
        self.components_ = evecs[:, idx].T
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xc = np.asarray(X, dtype=np.float64) - self.mean_
        return Xc @ self.components_.T
```

---

## Lesson 07 — Singular Value Decomposition and PSD Matrices

```python
def svd_pseudoinverse(A: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    cutoff = rcond * (s[0] if len(s) > 0 else 1.0)
    s_inv = np.where(s > cutoff, 1.0 / np.maximum(s, 1e-30), 0.0)
    return (Vt.T * s_inv) @ U.T


def optimal_rank_for_energy(A: np.ndarray, target_energy: float = 0.95) -> int:
    _, s, _ = np.linalg.svd(A, full_matrices=False)
    cum = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(cum, target_energy) + 1)


def nearest_psd(M: np.ndarray) -> np.ndarray:
    M_sym = 0.5 * (M + M.T)
    evals, Q = np.linalg.eigh(M_sym)
    evals_clipped = np.maximum(evals, 0.0)
    return (Q * evals_clipped) @ Q.T
```

---

## Lesson 08 — Limits, Derivatives, and Partial Derivatives

```python
def directional_derivative(f, x: np.ndarray, d: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(d, dtype=np.float64)
    u = u / np.linalg.norm(u)
    h = 1e-6
    grad = np.zeros_like(x)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        grad[i] = (f(xp) - f(xm)) / (2.0 * h)
    return float(grad @ u)


def gelu_approx_and_grad(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(z, dtype=np.float64)
    c = np.sqrt(2.0 / np.pi)
    u = c * (z + 0.044715 * z ** 3)
    t = np.tanh(u)
    val = 0.5 * z * (1.0 + t)
    du_dz = c * (1.0 + 3.0 * 0.044715 * z ** 2)
    grad = 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t ** 2) * du_dz
    return val, grad


def gradcheck(f, grad_f, x: np.ndarray, tol: float = 1e-7) -> tuple[bool, float]:
    x = np.asarray(x, dtype=np.float64)
    g_ana = np.asarray(grad_f(x), dtype=np.float64)
    g_num = np.zeros_like(x)
    h = 1e-6
    for idx in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[idx] += h
        xm[idx] -= h
        g_num[idx] = (f(xp) - f(xm)) / (2.0 * h)
    rel_err = float(np.linalg.norm(g_ana - g_num) / max(np.linalg.norm(g_ana) + np.linalg.norm(g_num), 1e-12))
    if rel_err > tol:
        worst_idx = np.unravel_index(np.argmax(np.abs(g_ana - g_num)), x.shape)
        print(f"Gradcheck failed at index {worst_idx}: rel_err={rel_err:.3e}")
        return False, rel_err
    return True, rel_err
```

---

## Lesson 09 — Chain Rule, Gradients, and Jacobians

```python
def softmax_jacobian(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - np.max(z))
    p = e / np.sum(e)
    return np.diag(p) - np.outer(p, p)


def layernorm_vjp(x: np.ndarray, grad_y: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    d = x.size
    mu = np.mean(x)
    var = np.mean((x - mu) ** 2)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mu) * inv_std
    mean_g = np.mean(grad_y)
    mean_gx = np.mean(grad_y * x_hat)
    return inv_std * (grad_y - mean_g - x_hat * mean_gx)


def residual_block_vjp(X: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, grad_Y: np.ndarray) -> dict:
    Z1 = X @ W1.T + b1
    H = np.tanh(Z1)
    dH = grad_Y @ W2
    dW2 = grad_Y.T @ H
    dZ1 = dH * (1.0 - H ** 2)
    dW1 = dZ1.T @ X
    db1 = np.sum(dZ1, axis=0)
    dX = grad_Y + dZ1 @ W1
    return {"X": dX, "W1": dW1, "b1": db1, "W2": dW2}
```

---

## Lesson 10 — Hessian Matrices and Taylor Approximation

```python
def classify_critical_point(H: np.ndarray, tol: float = 1e-10) -> str:
    evals = np.linalg.eigvalsh(0.5 * (H + H.T))
    if np.all(evals > tol):
        return "local_min"
    if np.all(evals < -tol):
        return "local_max"
    if np.any(evals > tol) and np.any(evals < -tol):
        return "saddle"
    return "degenerate"


def hessian_vector_product_fd(grad_f, x: np.ndarray, v: np.ndarray, h: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return (grad_f(x + h * v) - grad_f(x - h * v)) / (2.0 * h)


def newton_armijo(f, grad_f, hess_f, x0: np.ndarray, max_iter: int = 50) -> np.ndarray:
    x = np.asarray(x0, dtype=np.float64).copy()
    d = x.size
    for _ in range(max_iter):
        g = grad_f(x)
        if np.linalg.norm(g) < 1e-10:
            break
        H = 0.5 * (hess_f(x) + hess_f(x).T)
        min_eig = float(np.min(np.linalg.eigvalsh(H)))
        if min_eig <= 1e-6:
            H = H + (1e-6 - min_eig + 1e-3) * np.eye(d)
        direction = -np.linalg.solve(H, g)
        alpha = 1.0
        fx = f(x)
        slope = float(g @ direction)
        while f(x + alpha * direction) > fx + 1e-4 * alpha * slope and alpha > 1e-10:
            alpha *= 0.5
        x = x + alpha * direction
    return x
```

---

## Lesson 11 — Convex and Non-Convex Optimization

```python
def is_strongly_convex_quadratic(Q: np.ndarray, tol: float = 1e-10) -> tuple[bool, float]:
    Q_sym = 0.5 * (Q + Q.T)
    min_eig = float(np.min(np.linalg.eigvalsh(Q_sym)))
    return bool(min_eig > tol), min_eig


def projected_gd_box(grad_f, x0: np.ndarray, low: float, high: float, lr: float = 0.1, steps: int = 100) -> np.ndarray:
    x = np.clip(np.asarray(x0, dtype=np.float64), low, high)
    for _ in range(steps):
        x = np.clip(x - lr * grad_f(x), low, high)
    return x


def verify_kl_nonnegative(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / np.sum(p)
    q = q / np.sum(q)
    mask = p > 0
    kl = float(np.sum(p[mask] * np.log(p[mask] / q[mask])))
    assert kl >= -1e-12
    return kl
```

---

## Lesson 12 — Gradient Descent, SGD, and Mini-Batch Gradient Descent

```python
def step_decay_sgd(X: np.ndarray, y: np.ndarray, lr0: float = 0.05, epochs: int = 30) -> tuple[np.ndarray, list[float]]:
    rng = np.random.default_rng(42)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    losses = []
    for ep in range(epochs):
        lr = lr0 / np.sqrt(ep + 1.0)
        perm = rng.permutation(n)
        for start in range(0, n, 16):
            idx = perm[start : start + 16]
            g = (X[idx].T @ (X[idx] @ w - y[idx])) / len(idx)
            w -= lr * g
        losses.append(float(0.5 * np.mean((X @ w - y) ** 2)))
    return w, losses


def gd_armijo(f, grad_f, x0: np.ndarray, steps: int = 50) -> np.ndarray:
    x = np.asarray(x0, dtype=np.float64).copy()
    for _ in range(steps):
        g = grad_f(x)
        alpha = 1.0
        fx = f(x)
        g2 = float(np.sum(g ** 2))
        while f(x - alpha * g) > fx - 1e-4 * alpha * g2 and alpha > 1e-10:
            alpha *= 0.5
        x -= alpha * g
    return x


def polyak_averaged_sgd(X: np.ndarray, y: np.ndarray, batch_size: int = 8, lr: float = 0.02, epochs: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    w_sum = np.zeros(d, dtype=np.float64)
    count = 0
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            g = (X[idx].T @ (X[idx] @ w - y[idx])) / len(idx)
            w -= lr * g
            w_sum += w
            count += 1
    return w, w_sum / count
```

---

## Lesson 13 — Momentum, RMSProp, and Adam Optimizers

```python
def nesterov_optimize(grad_f, x0: np.ndarray, lr: float = 0.03, beta: float = 0.85, steps: int = 40) -> np.ndarray:
    x = np.asarray(x0, dtype=np.float64).copy()
    v = np.zeros_like(x)
    for _ in range(steps):
        v = beta * v + grad_f(x - lr * beta * v)
        x = x - lr * v
    return x


def adamw_step(w, g, m, v, t: int, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.01):
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * (g ** 2)
    m_hat = m_new / (1.0 - beta1 ** t)
    v_hat = v_new / (1.0 - beta2 ** t)
    w_new = w * (1.0 - lr * weight_decay) - lr * m_hat / (np.sqrt(v_hat) + eps)
    return w_new, m_new, v_new


def compare_adam_bias_correction(steps: int = 20):
    rng = np.random.default_rng(42)
    w_bias, w_corr = np.array([2.0]), np.array([2.0])
    m_b = v_b = m_c = v_c = np.zeros(1)
    hist_bias, hist_corr = [], []
    for t in range(1, steps + 1):
        noise = rng.normal(scale=0.1, size=1)
        g_b = w_bias + noise
        m_b = 0.9 * m_b + 0.1 * g_b
        v_b = 0.999 * v_b + 0.001 * (g_b ** 2)
        step_b = 0.1 * m_b / (np.sqrt(v_b) + 1e-8)
        w_bias -= step_b
        hist_bias.append(float(np.abs(step_b[0])))

        g_c = w_corr + noise
        m_c = 0.9 * m_c + 0.1 * g_c
        v_c = 0.999 * v_c + 0.001 * (g_c ** 2)
        step_c = 0.1 * (m_c / (1.0 - 0.9 ** t)) / (np.sqrt(v_c / (1.0 - 0.999 ** t)) + 1e-8)
        w_corr -= step_c
        hist_corr.append(float(np.abs(step_c[0])))
    return hist_bias, hist_corr
```

---

## Lesson 14 — Learning Rate Schedules and Numerical Stability

```python
def exponential_decay_lr(t: int, lr0: float, decay_rate: float) -> float:
    return float(lr0 * np.exp(-decay_rate * t))


def cross_entropy_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    logits = np.asarray(logits, dtype=np.float64)
    m = np.max(logits, axis=-1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(logits - m), axis=-1, keepdims=True))
    log_probs = logits - lse
    B = logits.shape[0]
    return float(-np.mean(log_probs[np.arange(B), targets]))


def one_cycle_lr(t: int, total_steps: int, lr_max: float, pct_start: float = 0.3, div_factor: float = 25.0) -> float:
    lr_init = lr_max / div_factor
    lr_min = lr_init / 100.0
    up_steps = max(1, int(pct_start * total_steps))
    if t < up_steps:
        p = t / up_steps
        return float(lr_init + 0.5 * (lr_max - lr_init) * (1.0 - np.cos(np.pi * p)))
    down_steps = max(1, total_steps - up_steps)
    p = min(1.0, (t - up_steps) / down_steps)
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + np.cos(np.pi * p)))
```
