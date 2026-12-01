# Module 02 Assessment Solutions

## Part A — Conceptual & Mathematical Questions (40 points)
1. **Bessel's Correction & Unbiased Variance (8 pts)**:
   Because the sample mean $\bar{X}$ is estimated from the same $n$ observations, the squared deviations $(X_i - \bar{X})^2$ are systematically smaller than $(X_i - \mu)^2$ by $\operatorname{Var}(\bar{X}) = \sigma^2 / n$. Specifically:
   $$\mathbb{E}\left[\frac{1}{n}\sum_{i=1}^n (X_i - \bar{X})^2\right] = \frac{n - 1}{n}\sigma^2.$$
   Multiplying by $\frac{n}{n-1}$—that is, dividing the sum of squared deviations by $n - 1$ degrees of freedom—yields an unbiased estimator $s^2 = \frac{1}{n-1}\sum_{i=1}^n (X_i - \bar{X})^2$ with $\mathbb{E}[s^2] = \sigma^2$.

2. **Base-Rate Fallacy in Fraud Detection (8 pts)**:
   Let $P(F) = 0.005$, $P(\neg F) = 0.995$, $P(A \mid F) = 0.96$, and $P(A \mid \neg F) = 1 - 0.98 = 0.02$. By Bayes' theorem:
   $$P(F \mid A) = \frac{0.96 \times 0.005}{0.96 \times 0.005 + 0.02 \times 0.995} = \frac{0.0048}{0.0048 + 0.0199} = \frac{0.0048}{0.0247} \approx 0.1943 \text{ (19.43\%)}.$$
   Even with $98\%$ specificity, the $2\%$ false positive rate applies to the $99.5\%$ legitimate base rate, generating roughly $4\times$ more false alerts than true fraud alerts.

3. **CLT vs LLN (8 pts)**:
   - **LLN**: The sample mean $\bar{X}_n$ converges in probability (Weak LLN) and almost surely (Strong LLN) to the true population mean $\mu$ as $n \to \infty$ (assuming $\mathbb{E}[|X|] < \infty$).
   - **CLT**: The standardized sample mean $\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}}$ converges in distribution to $\mathcal{N}(0, 1)$ (assuming finite variance $\sigma^2 < \infty$), regardless of the parent distribution's shape.
   - The standard error $\sigma / \sqrt{n}$ shrinks at rate $O(n^{-1/2})$: cutting uncertainty in half requires $4\times$ as many samples.

4. **P-Value Misconceptions & Multiple Testing (8 pts)**:
   - A $p$-value is $P(\text{data as or more extreme} \mid H_0)$, a conditional probability under $H_0$, **not** the posterior probability $P(H_0 \mid \text{data})$ (computing $P(H_0 \mid \text{data})$ requires Bayes' rule and a prior $P(H_0)$).
   - Across $m = 20$ independent true nulls at $\alpha = 0.05$, the family-wise false positive probability is:
     $$P(\ge 1 \text{ false positive}) = 1 - (1 - 0.05)^{20} = 1 - 0.95^{20} \approx 0.6415 \text{ (64.15\%)}.$$

5. **MLE vs MAP Regularization (8 pts)**:
   Maximizing the log-posterior is equivalent to minimizing the negative log-posterior:
   $$-\log p(\theta \mid X, y) \propto -\log p(y \mid X, \theta) - \log p(\theta) = \frac{1}{2\sigma^2}\|y - X\theta\|_2^2 + \frac{1}{2\tau^2}\|\theta\|_2^2 + \text{const}.$$
   Multiplying through by $2\sigma^2$ gives the exact Ridge objective $\|y - X\theta\|_2^2 + \lambda \|\theta\|_2^2$ with $\lambda = \sigma^2 / \tau^2$.

## Part B — Computational & Statistical Coding Tasks (40 points)
```python
import numpy as np
from scipy import stats


def welch_ttest(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Compute Welch's two-sample t-statistic, degrees of freedom, and two-sided p-value."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n1, n2 = a.size, b.size
    v1, v2 = np.var(a, ddof=1) / n1, np.var(b, ddof=1) / n2
    se = np.sqrt(v1 + v2)
    t_stat = (np.mean(a) - np.mean(b)) / se
    df = (v1 + v2) ** 2 / ((v1 ** 2) / (n1 - 1) + (v2 ** 2) / (n2 - 1))
    p_val = 2.0 * float(stats.t.sf(np.abs(t_stat), df=df))
    return float(t_stat), float(df), p_val


def bootstrap_mean_diff_ci(
    control: np.ndarray,
    treat: np.ndarray,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute percentile bootstrap CI for mean(treat) - mean(control)."""
    rng = np.random.default_rng(seed)
    c = np.asarray(control, dtype=np.float64)
    t = np.asarray(treat, dtype=np.float64)
    obs = float(np.mean(t) - np.mean(c))
    c_idx = rng.integers(0, len(c), size=(n_boot, len(c)))
    t_idx = rng.integers(0, len(t), size=(n_boot, len(t)))
    diffs = t[t_idx].mean(axis=1) - c[c_idx].mean(axis=1)
    ci_low, ci_high = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return obs, float(ci_low), float(ci_high)


def beta_binomial_update(
    alpha_prior: float, beta_prior: float, successes: int, trials: int
) -> tuple[float, float, float, float]:
    """Return posterior (alpha, beta, mean, std) for Beta-Binomial conjugate updating."""
    a_post = alpha_prior + successes
    b_post = beta_prior + (trials - successes)
    mean_post = a_post / (a_post + b_post)
    var_post = (a_post * b_post) / (((a_post + b_post) ** 2) * (a_post + b_post + 1.0))
    return float(a_post), float(b_post), float(mean_post), float(np.sqrt(var_post))


# Verification
rng = np.random.default_rng(42)
x = rng.normal(10.0, 2.0, size=45)
y = rng.normal(11.1, 3.0, size=50)
t_val, df_val, p_val = welch_ttest(x, y)
ref = stats.ttest_ind(x, y, equal_var=False)
assert np.isclose(t_val, ref.statistic, atol=1e-10)
assert np.isclose(p_val, ref.pvalue, atol=1e-10)
```

## Part C — Mini-Project Check (20 points)
Verify that `13_Mini_Project_Financial_AB_Testing_and_Risk_Stats.ipynb` executes cleanly top-to-bottom and produces:
1. Sample size & power curves for the checkout conversion experiment.
2. Two-proportion z-test + Welch t-test on revenue + 5,000-resample bootstrap CI.
3. Daily portfolio return simulation yielding 95% and 99% Historical VaR, Parametric Normal VaR, Monte Carlo VaR, and Expected Shortfall (CVaR).
