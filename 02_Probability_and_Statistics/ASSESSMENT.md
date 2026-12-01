# Module 02 Assessment — Probability and Statistics

Complete this assessment independently after finishing Lessons 01–13. Check your work against [Assessment Solutions](../solutions/02_Probability_and_Statistics/ASSESSMENT_SOLUTIONS.md).

## Part A — Conceptual & Mathematical Questions (40 points)
1. **Bessel's Correction & Unbiased Variance (8 pts)**: Why does the sample variance formula divide by $n - 1$ rather than $n$ when estimating population variance $\sigma^2$? State precisely what $\mathbb{E}\left[\frac{1}{n}\sum_{i=1}^n (X_i - \bar{X})^2\right]$ equals.
2. **Base-Rate Fallacy in Fraud Detection (8 pts)**: Suppose card fraud occurs in $0.5\%$ of transactions. A model has $96\%$ sensitivity (true positive rate) and $98\%$ specificity (true negative rate). Compute $P(\text{Fraud} \mid \text{Alert})$ analytically and explain why precision is much lower than $96\%$.
3. **CLT vs LLN (8 pts)**: Contrast what the Law of Large Numbers (LLN) and the Central Limit Theorem (CLT) say about the sample mean $\bar{X}_n$ as $n \to \infty$, including convergence rate of the standard error.
4. **P-Value Misconceptions & Multiple Testing (8 pts)**: Why is "$p = 0.03$ means there is a $3\%$ probability that the null hypothesis is true" incorrect? If you run $20$ independent hypothesis tests at $\alpha = 0.05$ when all null hypotheses are true, what is the probability of at least one false positive?
5. **MLE vs MAP Regularization (8 pts)**: Show mathematically why placing a zero-mean isotropic Gaussian prior $\theta \sim \mathcal{N}(0, \tau^2 I)$ on linear regression weights under Gaussian noise $\mathcal{N}(X\theta, \sigma^2 I)$ yields Ridge (L2) regularization.

## Part B — Computational & Statistical Coding Tasks (40 points)
6. **Two-Sample Welch's t-Test from Scratch (15 pts)**: Write a Python function `welch_ttest(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]` that computes the $t$-statistic, Welch–Satterthwaite degrees of freedom, and two-sided $p$-value using `scipy.stats.t.sf`, without calling `scipy.stats.ttest_ind`. Verify it matches `scipy.stats.ttest_ind(..., equal_var=False)` to `1e-10`.
7. **Bootstrap Confidence Interval (15 pts)**: Write `bootstrap_mean_diff_ci(control: np.ndarray, treat: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]` returning `(observed_diff, ci_low, ci_high)` via percentile bootstrap.
8. **Beta-Binomial Conjugate Updater (10 pts)**: Write `beta_binomial_update(alpha_prior: float, beta_prior: float, successes: int, trials: int) -> tuple[float, float, float, float]` returning `(alpha_post, beta_post, post_mean, post_std)`.

## Part C — Mini-Project Verification (20 points)
9. Verify that `13_Mini_Project_Financial_AB_Testing_and_Risk_Stats.ipynb` runs end-to-end with `seed=42`, reports a statistical power calculation, a two-proportion A/B test with bootstrap confidence interval, and both 95% and 99% historical & Monte Carlo Value-at-Risk (VaR) / Conditional VaR (CVaR) estimates.
