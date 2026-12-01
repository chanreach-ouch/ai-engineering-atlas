# Module 02 Exercise Solutions

Complete reference solutions for Section 11 exercises across Notebooks `01`–`12`.

---

## Lesson 01 — Descriptive Statistics, Population, and Samples
```python
import numpy as np
import pandas as pd


def winsorized_mean(x: np.ndarray, proportion: float = 0.1) -> float:
    arr = np.asarray(x, dtype=np.float64)
    lo, hi = np.quantile(arr, [proportion, 1.0 - proportion])
    return float(np.mean(np.clip(arr, lo, hi)))


def welford_variance(x: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(x, dtype=np.float64)
    n = 0
    mean = 0.0
    m2 = 0.0
    for val in arr:
        n += 1
        delta = val - mean
        mean += delta / n
        delta2 = val - mean
        m2 += delta * delta2
    if n < 2:
        raise ValueError("Need at least 2 observations for sample variance.")
    return float(mean), float(m2 / (n - 1))


def grouped_robust_summary(values: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"group": groups, "value": np.asarray(values, dtype=np.float64)})
    rows = []
    for g, grp in df.groupby("group"):
        v = grp["value"].to_numpy()
        med = float(np.median(v))
        q1, q3 = np.quantile(v, [0.25, 0.75])
        mad = float(np.median(np.abs(v - med)))
        rows.append({
            "group": g,
            "count": int(v.size),
            "median": med,
            "iqr": float(q3 - q1),
            "mad_scaled": 1.4826 * mad,
        })
    return pd.DataFrame(rows)
```

---

## Lesson 02 — Probability Theory and Conditional Probability
```python
import numpy as np
import pandas as pd


def check_independence(p_a: float, p_b: float, p_a_and_b: float, tol: float = 1e-6) -> tuple[bool, float]:
    prod = p_a * p_b
    lift = p_a_and_b / prod if prod > 0 else float("nan")
    return abs(p_a_and_b - prod) <= tol, float(lift)


def birthday_probability(k: int, n_trials: int = 5000, seed: int = 42) -> tuple[float, float]:
    p_distinct = 1.0
    for i in range(k):
        p_distinct *= (365 - i) / 365.0
    exact = 1.0 - p_distinct

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 365, size=(n_trials, k))
    draws_sorted = np.sort(draws, axis=1)
    has_match = np.any(draws_sorted[:, 1:] == draws_sorted[:, :-1], axis=1)
    return float(exact), float(np.mean(has_match))


def simpson_paradox_check(
    df: pd.DataFrame, treatment_col: str, outcome_col: str, confounder_col: str
) -> dict:
    agg_1 = float(df.loc[df[treatment_col] == 1, outcome_col].mean())
    agg_0 = float(df.loc[df[treatment_col] == 0, outcome_col].mean())
    agg_diff = agg_1 - agg_0

    stratum_diffs = {}
    for s, sub in df.groupby(confounder_col):
        r1 = float(sub.loc[sub[treatment_col] == 1, outcome_col].mean())
        r0 = float(sub.loc[sub[treatment_col] == 0, outcome_col].mean())
        stratum_diffs[s] = r1 - r0

    reversal = (
        agg_diff != 0
        and all(d != 0 and np.sign(d) != np.sign(agg_diff) for d in stratum_diffs.values())
    )
    return {"aggregate_diff": agg_diff, "stratum_diffs": stratum_diffs, "reversal_detected": bool(reversal)}
```

---

## Lesson 03 — Bayes Theorem and Bayesian Inference
```python
import numpy as np
from scipy import stats


def bayes_alert_precision(prevalence: float, sensitivity: float, specificity: float) -> float:
    tp = sensitivity * prevalence
    fp = (1.0 - specificity) * (1.0 - prevalence)
    return float(tp / (tp + fp))


def beta_posterior_prob_beats_target(
    alpha_post: float, beta_post: float, target: float, n_draws: int = 20000, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.beta(alpha_post, beta_post, size=n_draws)
    mc_prob = float(np.mean(draws > target))
    exact_prob = float(1.0 - stats.beta.cdf(target, alpha_post, beta_post))
    return mc_prob, exact_prob


def thompson_sampling_sim(true_rates: list[float], n_rounds: int = 2000, seed: int = 42) -> tuple[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = len(true_rates)
    alphas = np.ones(k, dtype=np.float64)
    betas = np.ones(k, dtype=np.float64)
    counts = np.zeros(k, dtype=np.int64)
    total_reward = 0

    for _ in range(n_rounds):
        sampled_theta = rng.beta(alphas, betas)
        arm = int(np.argmax(sampled_theta))
        reward = int(rng.random() < true_rates[arm])
        counts[arm] += 1
        total_reward += reward
        alphas[arm] += reward
        betas[arm] += 1 - reward

    return total_reward, counts
```

---

## Lesson 04 — Random Variables, Expectation, Variance, and Covariance
```python
import numpy as np


def linear_combo_stats(
    mu_x: float, var_x: float, mu_y: float, var_y: float, cov_xy: float, a: float, b: float
) -> tuple[float, float, float]:
    mean_c = a * mu_x + b * mu_y
    var_c = (a ** 2) * var_x + (b ** 2) * var_y + 2.0 * a * b * cov_xy
    return float(mean_c), float(var_c), float(np.sqrt(var_c))


def minimum_variance_weights(Sigma: np.ndarray) -> tuple[np.ndarray, float]:
    S = np.asarray(Sigma, dtype=np.float64)
    s1_sq, s2_sq, s12 = S[0, 0], S[1, 1], S[0, 1]
    denom = s1_sq + s2_sq - 2.0 * s12
    w1 = (s2_sq - s12) / denom
    w = np.array([w1, 1.0 - w1], dtype=np.float64)
    min_std = float(np.sqrt(w @ S @ w))
    return w, min_std


def verify_law_of_total_variance(n_samples: int = 50000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    g = rng.binomial(1, 0.4, size=n_samples)
    y = np.where(g == 0, rng.normal(10.0, 2.0, size=n_samples), rng.normal(20.0, 4.0, size=n_samples))
    total_var = float(np.var(y, ddof=1))
    p0, p1 = float(np.mean(g == 0)), float(np.mean(g == 1))
    m0, m1 = float(np.mean(y[g == 0])), float(np.mean(y[g == 1]))
    v0, v1 = float(np.var(y[g == 0], ddof=1)), float(np.var(y[g == 1], ddof=1))
    exp_cond_var = p0 * v0 + p1 * v1
    grand_m = p0 * m0 + p1 * m1
    var_cond_mean = p0 * (m0 - grand_m) ** 2 + p1 * (m1 - grand_m) ** 2
    return total_var, float(exp_cond_var), float(var_cond_mean)
```

---

## Lesson 05 — Discrete Distributions: Bernoulli, Binomial, and Poisson
```python
import math
import numpy as np
from scipy import stats


def binomial_tail_prob(n: int, p: float, k_min: int) -> float:
    ks = np.arange(k_min, n + 1)
    lgamma_vec = np.vectorize(math.lgamma, otypes=[np.float64])
    log_choose = lgamma_vec(n + 1) - lgamma_vec(ks + 1) - lgamma_vec(n - ks + 1)
    probs = np.exp(log_choose + ks * np.log(p) + (n - ks) * np.log1p(-p))
    return float(np.sum(probs))


def simulate_poisson_as_bernoulli_grid(
    lam: float, n_slots: int = 10000, n_sims: int = 5000, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    counts = rng.binomial(n=n_slots, p=lam / n_slots, size=n_sims)
    return float(np.mean(counts)), float(np.var(counts, ddof=1))


def dispersion_test_summary(counts: np.ndarray) -> dict[str, float]:
    arr = np.asarray(counts, dtype=np.float64)
    mu = float(np.mean(arr))
    var = float(np.var(arr, ddof=1))
    q95 = float(np.quantile(arr, 0.95))
    emp_tail = float(np.mean(arr >= q95))
    poiss_tail = float(stats.poisson.sf(q95 - 1e-9, mu=mu))
    return {
        "mean": mu,
        "var": var,
        "dispersion_ratio": var / mu if mu > 0 else float("nan"),
        "emp_tail_prob": emp_tail,
        "poisson_tail_prob": poiss_tail,
    }
```

---

## Lesson 06 — Continuous Distributions: Uniform, Normal, and Exponential
```python
import numpy as np
from scipy import stats


def z_score_interval_prob(a: float, b: float, mu: float, sigma: float) -> float:
    return float(stats.norm.cdf((b - mu) / sigma) - stats.norm.cdf((a - mu) / sigma))


def empirical_68_95_997(
    mu: float = 0.0, sigma: float = 1.0, n: int = 50000, seed: int = 42
) -> dict[int, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    draws = rng.normal(mu, sigma, size=n)
    out = {}
    for k in (1, 2, 3):
        sim_p = float(np.mean(np.abs(draws - mu) <= k * sigma))
        exact_p = float(stats.norm.cdf(k) - stats.norm.cdf(-k))
        out[k] = (sim_p, exact_p)
    return out


def inverse_cdf_pareto(alpha: float, x_m: float, size: int = 20000, seed: int = 42) -> tuple[np.ndarray, float, float]:
    rng = np.random.default_rng(seed)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=size)
    samples = x_m / ((1.0 - u) ** (1.0 / alpha))
    emp_med = float(np.median(samples))
    theo_med = float(x_m * (2.0 ** (1.0 / alpha)))
    return samples, emp_med, theo_med
```

---

## Lesson 07 — Law of Large Numbers and Central Limit Theorem
```python
import numpy as np
import pandas as pd
from scipy import stats


def standard_error_comparison(sigma: float, sample_sizes: list[int]) -> dict[int, float]:
    return {n: float(sigma / np.sqrt(n)) for n in sample_sizes}


def monte_carlo_integral_exp_neg_x2(n_samples: int, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=n_samples)
    vals = np.exp(-(u ** 2))
    est = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / np.sqrt(n_samples))
    return est, se


def clt_convergence_table(
    n_list: list[int] | None = None, m_reps: int = 3000, seed: int = 42
) -> pd.DataFrame:
    if n_list is None:
        n_list = [5, 20, 100, 500]
    rng = np.random.default_rng(seed)
    p = 0.05
    sigma = np.sqrt(p * (1.0 - p))
    rows = []
    for n in n_list:
        means = rng.binomial(n=n, p=p, size=m_reps) / n
        theo_se = float(sigma / np.sqrt(n))
        z = (means - p) / theo_se
        _, ks_p = stats.kstest(z, "norm")
        rows.append({
            "n": n,
            "emp_se": float(np.std(means, ddof=1)),
            "theo_se": theo_se,
            "ks_pvalue": float(ks_p),
        })
    return pd.DataFrame(rows)
```

---

## Lesson 08 — Sampling Methods and Confidence Intervals
```python
import math
import numpy as np
from scipy import stats


def required_sample_size_proportion(margin_of_error: float, p_est: float = 0.5, confidence: float = 0.95) -> int:
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    return int(math.ceil((z ** 2) * p_est * (1.0 - p_est) / (margin_of_error ** 2)))


def finite_population_t_ci(x: np.ndarray, N_pop: int, alpha: float = 0.05) -> tuple[float, float, float]:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    mean = float(np.mean(arr))
    fpc = math.sqrt((N_pop - n) / (N_pop - 1))
    se = float(np.std(arr, ddof=1) / math.sqrt(n)) * fpc
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return mean, mean - t_crit * se, mean + t_crit * se


def neyman_allocation(strata_sizes: np.ndarray, strata_stds: np.ndarray, total_n: int) -> np.ndarray:
    weights = np.asarray(strata_sizes, dtype=np.float64) * np.asarray(strata_stds, dtype=np.float64)
    raw = total_n * weights / np.sum(weights)
    alloc = np.floor(raw).astype(int)
    remainder = total_n - int(np.sum(alloc))
    if remainder > 0:
        frac_idx = np.argsort(-(raw - alloc))[:remainder]
        alloc[frac_idx] += 1
    return alloc
```

---

## Lesson 09 — Hypothesis Testing, P-Values, and T-Tests
```python
import numpy as np
from scipy import stats


def one_sample_ttest(x: np.ndarray, mu0: float) -> tuple[float, float]:
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    t_stat = float((np.mean(arr) - mu0) / (np.std(arr, ddof=1) / np.sqrt(n)))
    p_val = 2.0 * float(stats.t.sf(np.abs(t_stat), df=n - 1))
    return t_stat, p_val


def estimate_power_welch(
    mu1: float, mu2: float, sd1: float, sd2: float, n1: int, n2: int, alpha: float = 0.05, n_sims: int = 3000, seed: int = 42
) -> float:
    rng = np.random.default_rng(seed)
    a = rng.normal(mu1, sd1, size=(n_sims, n1))
    b = rng.normal(mu2, sd2, size=(n_sims, n2))
    _, p_vals = stats.ttest_ind(a, b, axis=1, equal_var=False)
    return float(np.mean(p_vals < alpha))


def peeking_false_positive_rate(
    n_looks: int = 10, step_n: int = 50, n_experiments: int = 1500, alpha: float = 0.05, seed: int = 42
) -> float:
    rng = np.random.default_rng(seed)
    false_positives = 0
    for _ in range(n_experiments):
        stream = rng.normal(0.0, 1.0, size=n_looks * step_n)
        for k in range(1, n_looks + 1):
            _, p_val = stats.ttest_1samp(stream[: k * step_n], popmean=0.0)
            if p_val < alpha:
                false_positives += 1
                break
    return float(false_positives / n_experiments)
```

---

## Lesson 10 — Chi-Square Tests and ANOVA
```python
import numpy as np
import pandas as pd
from scipy import stats


def cramers_v(table: np.ndarray) -> float:
    O = np.asarray(table, dtype=np.float64)
    chi2, _, _, _ = stats.chi2_contingency(O, correction=False)
    n = np.sum(O)
    k = min(O.shape[0] - 1, O.shape[1] - 1)
    return float(np.sqrt(chi2 / (n * k)))


def bonferroni_pairwise_welch(
    groups: list[np.ndarray], names: list[str], alpha: float = 0.05
) -> pd.DataFrame:
    m = len(groups) * (len(groups) - 1) // 2
    rows = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            t_stat, raw_p = stats.ttest_ind(groups[i], groups[j], equal_var=False)
            adj_p = min(1.0, float(raw_p) * m)
            rows.append({
                "group_a": names[i],
                "group_b": names[j],
                "t_stat": float(t_stat),
                "raw_p": float(raw_p),
                "adj_p": adj_p,
                "significant": adj_p < alpha,
            })
    return pd.DataFrame(rows)


def anova_eta_squared(*groups: np.ndarray) -> dict[str, float]:
    arrs = [np.asarray(g, dtype=np.float64) for g in groups]
    grand = float(np.mean(np.concatenate(arrs)))
    ssb = sum(a.size * (float(np.mean(a)) - grand) ** 2 for a in arrs)
    sst = sum(float(np.sum((a - grand) ** 2)) for a in arrs)
    f_stat, p_val = stats.f_oneway(*arrs)
    return {"f_stat": float(f_stat), "p_value": float(p_val), "eta_squared": float(ssb / sst)}
```

---

## Lesson 11 — Maximum Likelihood and MAP Estimation
```python
import math
import numpy as np


def poisson_mle(counts: np.ndarray) -> tuple[float, float]:
    c = np.asarray(counts, dtype=np.int64)
    lam_mle = float(np.mean(c))
    lgamma_vec = np.vectorize(math.lgamma, otypes=[np.float64])
    ll = float(np.sum(c * np.log(lam_mle) - lam_mle - lgamma_vec(c + 1)))
    return lam_mle, ll


def ridge_closed_form_map(X: np.ndarray, y: np.ndarray, sigma2: float, tau2: float) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    lam = sigma2 / tau2
    reg = lam * np.eye(X_arr.shape[1])
    reg[0, 0] = 0.0  # do not regularize intercept
    return np.linalg.solve(X_arr.T @ X_arr + reg, X_arr.T @ y_arr)


def laplace_map_1d(y_mean: float, n: int, sigma2: float, b: float) -> float:
    threshold = sigma2 / (n * b)
    return float(np.sign(y_mean) * max(0.0, abs(y_mean) - threshold))
```

---

## Lesson 12 — A/B Testing, Bootstrap Methods, and Monte Carlo Simulation
```python
import numpy as np


def bootstrap_ci_1d(
    x: np.ndarray, stat_fn=np.mean, n_boot: int = 3000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(x, dtype=np.float64)
    est = float(stat_fn(arr))
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_stats = stat_fn(arr[idx], axis=1)
    lo, hi = np.quantile(boot_stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return est, float(lo), float(hi)


def permutation_test_mean_diff(a: np.ndarray, b: np.ndarray, n_perm: int = 4000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    obs = float(np.mean(b_arr) - np.mean(a_arr))
    pooled = np.concatenate([a_arr, b_arr])
    n_a = a_arr.size
    count_extreme = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        diff = float(np.mean(perm[n_a:]) - np.mean(perm[:n_a]))
        if abs(diff) >= abs(obs):
            count_extreme += 1
    return obs, float((count_extreme + 1) / (n_perm + 1))


def monte_carlo_var_cvar(
    mu_daily: float,
    sigma_daily: float,
    portfolio_value: float,
    horizon_days: int = 10,
    confidence: float = 0.95,
    n_sims: int = 20000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(mu_daily - 0.5 * (sigma_daily ** 2), sigma_daily, size=(n_sims, horizon_days))
    horizon_log_ret = np.sum(shocks, axis=1)
    losses = portfolio_value * (1.0 - np.exp(horizon_log_ret))
    var_usd = float(np.quantile(losses, confidence))
    cvar_usd = float(np.mean(losses[losses >= var_usd]))
    return var_usd, cvar_usd
```
