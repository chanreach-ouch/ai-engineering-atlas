# Module 01 Assessment — Mathematics for AI

Complete this assessment independently after finishing Lessons `01`–`15`. Compare your answers with [Assessment Solutions](../solutions/01_Mathematics_for_AI/ASSESSMENT_SOLUTIONS.md).

---

## Part A — Conceptual & Mathematical Derivations (40 points)

1. **Norms & Geometry (8 pts)**: Prove using the Cauchy-Schwarz inequality why cosine similarity always lies in $[-1, 1]$ for nonzero vectors $u, v \in \mathbb{R}^d$. When does equality hold?
2. **Rank, Null Space & Conditioning (8 pts)**: Suppose $A \in \mathbb{R}^{100 \times 10}$ has rank $8$. What is the dimension of its null space $\mathcal{N}(A)$? Why does solving $(A^\top A) w = A^\top y$ directly fail or lose precision when $\kappa(A) = 10^6$, and what decomposition should you use instead?
3. **Eigendecomposition vs. SVD (8 pts)**: Why is eigendecomposition insufficient for a general $m \times n$ matrix $X$, whereas SVD always exists? How are the right singular vectors of centered $X$ related to the eigenvectors of the sample covariance matrix $\frac{1}{m-1} X^\top X$?
4. **Jacobian & Backpropagation (8 pts)**: Given $z = Wx + b$ with $W \in \mathbb{R}^{m \times d}, x \in \mathbb{R}^d, b \in \mathbb{R}^m$ and scalar loss $L = \phi(z)$ with upstream gradient $g = \frac{\partial L}{\partial z} \in \mathbb{R}^m$, derive the exact shapes and formulas for $\frac{\partial L}{\partial W}$, $\frac{\partial L}{\partial x}$, and $\frac{\partial L}{\partial b}$.
5. **Hessian, Convexity & Adam Bias Correction (8 pts)**:
   - (a) A critical point has $\nabla f(x^*) = 0$ and Hessian eigenvalues $\{3.2, -0.4, 1.1\}$. Classify $x^*$ and explain why gradient descent can stall near it.
   - (b) Why does Adam divide $m_t$ and $v_t$ by $(1 - \beta_1^t)$ and $(1 - \beta_2^t)$ in early steps?

---

## Part B — Pure-NumPy Coding & Verification Tasks (40 points)

6. **Modified Gram-Schmidt QR Factorization (12 pts)**: Implement `modified_gram_schmidt(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]` for $A \in \mathbb{R}^{m \times n}$ ($m \ge n$, full column rank) returning orthonormal $Q \in \mathbb{R}^{m \times n}$ and upper-triangular $R \in \mathbb{R}^{n \times n}$ such that $\|Q^\top Q - I_n\|_F < 10^{-10}$ and $\|QR - A\|_F < 10^{-10}$.
7. **Rank-$k$ SVD Image/Matrix Compressor & Relative Error (10 pts)**: Implement `low_rank_approx(A: np.ndarray, k: int) -> tuple[np.ndarray, float]` returning the best rank-$k$ Frobenius approximation $A_k$ and the exact fraction of variance/energy retained $\frac{\sum_{i=1}^k \sigma_i^2}{\sum_{i=1}^r \sigma_i^2}$.
8. **Central Finite-Difference Gradient Checker (10 pts)**: Implement `numerical_gradient(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray` and verify an analytical gradient of $f(w) = \frac{1}{2}\|Xw - y\|_2^2 + \frac{\lambda}{2}\|w\|_2^2$ to relative error $< 10^{-7}$.
9. **Numerically Stable Log-Softmax (8 pts)**: Implement `log_softmax(logits: np.ndarray) -> np.ndarray` along the last axis so that inputs like `[1000.0, 1001.0, 999.0]` never overflow or produce `NaN`.

---

## Part C — Mini-Project Synthesis Check (20 points)

10. **Optimization Library Benchmark Verification (20 pts)**: In `15_Mini_Project_Optimization_Library_From_Scratch.ipynb`, verify that:
    - Your pure-NumPy `Adam` and `MomentumSGD` optimizers converge on the 2D Rosenbrock banana valley (`f(x, y) = (1 - x)^2 + 100(y - x^2)^2`) significantly closer to $(1, 1)$ than vanilla `SGD` under the same step budget.
    - Your `CosineAnnealingLR` + `clip_grad_norm` + `Adam` pipeline trains binary logistic regression cleanly and matches `scipy.optimize.minimize` (L-BFGS-B) final loss within tolerance.
