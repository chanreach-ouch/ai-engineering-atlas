# Module 07 Exercise Solutions — Time-Series and Financial Forecasting

Complete reference solutions for Section 11 exercises across Lessons `01`–`12`.

---

## Lesson 01 — Time-Series Fundamentals: Trends, Seasonality, Cycles, and Noise
1. **Hand $2 \times 4$ Centered Moving Average (`[100, 140, 120, 80, 110, 150, 130, 90]`)**:
   - Four-quarter averages: $\bar{y}_{0:3} = 110.0$, $\bar{y}_{1:4} = 112.5$, $\bar{y}_{2:5} = 115.0$, $\bar{y}_{3:6} = 117.5$, $\bar{y}_{4:7} = 120.0$.
   - Centered values at indices `2, 3, 4, 5`: `[111.25, 113.75, 116.25, 118.75]`.
2. **Additive vs. Log-Additive Residual Comparison**:
   ```python
   def compare_additive_vs_log(y: np.ndarray, period: int = 12) -> dict[str, float]:
       dec_add = scratch_classical_decompose(y, period=period, model="additive")
       dec_log = scratch_classical_decompose(np.log(y), period=period, model="additive")
       r_add = dec_add["resid"][~np.isnan(dec_add["resid"])]
       r_log = dec_log["resid"][~np.isnan(dec_log["resid"])]
       return {
           "add_resid_cv": float(np.std(r_add) / np.mean(y)),
           "log_resid_std": float(np.std(r_log)),
       }
   ```
3. **Leak-Free Quadratic Trend + Seasonal Forecaster**:
   ```python
   def fit_predict_trend_seasonal(y_train: np.ndarray, horizon: int, period: int = 12, degree: int = 2) -> np.ndarray:
       n = len(y_train)
       t_tr = np.arange(n, dtype=float)
       coeffs = np.polyfit(t_tr, y_train, deg=degree)
       detrended = y_train - np.polyval(coeffs, t_tr)
       seas = np.array([detrended[k::period].mean() for k in range(period)])
       seas -= seas.mean()
       t_te = np.arange(n, n + horizon, dtype=float)
       return np.polyval(coeffs, t_te) + np.array([seas[int(t) % period] for t in t_te])
   ```

---

## Lesson 02 — Stationarity, ADF/KPSS Tests, and Decomposition
1. **Revenue Differencing**: Raw `revenue_usd` fails ADF ($p > 0.05$) and rejects KPSS ($p < 0.05$) $\implies I(1)$ (or $I(1)$ + seasonal). First difference `np.diff(fin_df["revenue_usd"])` passes ADF ($p < 0.05$) and fails to reject KPSS ($p \ge 0.05$), while second differencing over-differences.
2. **Joint ADF–KPSS Diagnostic Function**:
   ```python
   from statsmodels.tsa.stattools import adfuller, kpss

   def diagnose_stationarity(y: np.ndarray, alpha: float = 0.05) -> str:
       p_adf = adfuller(y, regression="c")[1]
       p_kpss = kpss(y, regression="c", nlags="auto")[1]
       adf_stat = p_adf < alpha
       kpss_stat = p_kpss >= alpha
       if adf_stat and kpss_stat:
           return "stationary"
       if (not adf_stat) and (not kpss_stat):
           return "unit_root"
       if (not adf_stat) and kpss_stat:
           return "inconclusive"
       return "trend_conflict"
   ```
3. **Spurious Regression Monte Carlo**:
   ```python
   def spurious_rejection_rate(n_trials: int = 500, length: int = 200, seed: int = 42) -> tuple[float, float]:
       rng = np.random.default_rng(seed)
       raw_hits, diff_hits = 0, 0
       for _ in range(n_trials):
           x = np.cumsum(rng.normal(0, 1, length))
           y = np.cumsum(rng.normal(0, 1, length))
           for arr_x, arr_y, is_raw in [(x, y, True), (np.diff(x), np.diff(y), False)]:
               X = np.column_stack([np.ones(len(arr_x)), arr_x])
               b, *_ = np.linalg.lstsq(X, arr_y, rcond=None)
               res = arr_y - X @ b
               s2 = float(res @ res) / (len(arr_x) - 2)
               se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
               if abs(b[1] / se) > 2.0:
                   if is_raw:
                       raw_hits += 1
                   else:
                       diff_hits += 1
       return raw_hits / n_trials, diff_hits / n_trials
   ```

---

## Lesson 03 — ACF, PACF, and Naive / Seasonal-Naive Baselines
1. **White Noise Band & Ljung-Box**: With $n = 500$, $1.96 / \sqrt{500} \approx 0.0877$. On average $5\%$ ($\approx 1$ lag out of 20) crosses the band by chance, while `scratch_ljung_box(wn, lags=20)` yields $p > 0.05$.
2. **`AR(2)` PACF Cutoff**: Simulate $y_t = 0.6 y_{t-1} - 0.3 y_{t-2} + \varepsilon_t$ for $n=400$; `scratch_pacf_yw(y, nlags=15)` has sharp spikes at lags 1 and 2 and stays within $\pm 1.96/\sqrt{400} = \pm 0.098$ for lags $3\dots 15$.
3. **Baseline Suite**:
   ```python
   def evaluate_baselines(y: np.ndarray, test_size: int = 12, season_len: int = 12) -> pd.DataFrame:
       y_tr, y_te = y[:-test_size], y[-test_size:]
       scale = float(np.mean(np.abs(y_tr[season_len:] - y_tr[:-season_len])))
       avg_annual_drift = float(np.mean(y_tr[season_len:] - y_tr[:-season_len]))
       snaive = np.tile(y_tr[-season_len:], int(np.ceil(test_size / season_len)))[:test_size]
       s_drift = snaive + avg_annual_drift * (np.arange(test_size) // season_len + 1)
       preds = {
           "Naive": np.repeat(y_tr[-1], test_size),
           "Seasonal-Naive": snaive,
           "Drift": y_tr[-1] + ((y_tr[-1] - y_tr[0]) / (len(y_tr) - 1)) * np.arange(1, test_size + 1),
           "Seasonal-Drift": s_drift,
       }
       rows = []
       for name, p in preds.items():
           mae = float(np.mean(np.abs(y_te - p)))
           rmse = float(np.sqrt(np.mean((y_te - p) ** 2)))
           rows.append({"Model": name, "MAE": mae, "RMSE": rmse, "MASE": mae / scale})
       return pd.DataFrame(rows).sort_values("MASE")
   ```

---

## Lesson 04 — Moving Averages, Exponential Smoothing, and Holt-Winters
1. **Hand SES ($\alpha = 0.5, \ell_0 = 50, y = [54, 52, 60]$)**:
   - $\hat{y}_{1|0} = 50$, $\ell_1 = 0.5(54) + 0.5(50) = 52$; error $|54-50|=4$.
   - $\hat{y}_{2|1} = 52$, $\ell_2 = 0.5(52) + 0.5(52) = 52$; error $|52-52|=0$.
   - $\hat{y}_{3|2} = 52$, $\ell_3 = 0.5(60) + 0.5(52) = 56$; error $|60-52|=8$.
   - 1-step MAE $= (4 + 0 + 8) / 3 = 4.0$.
   ```python
   def ses_steps(y: np.ndarray, alpha: float = 0.5, l0: float = 50.0) -> tuple[np.ndarray, float]:
       levels = np.empty(len(y), dtype=float)
       errs = []
       l_prev = l0
       for i, val in enumerate(y):
           errs.append(abs(val - l_prev))
           l_prev = alpha * val + (1.0 - alpha) * l_prev
           levels[i] = l_prev
       return levels, float(np.mean(errs))
   ```
2. **Multiplicative Holt-Winters**:
   ```python
   from statsmodels.tsa.holtwinters import ExponentialSmoothing

   def hw_multiplicative_predict(y_train: np.ndarray, horizon: int, period: int = 12) -> np.ndarray:
       fit = ExponentialSmoothing(y_train, trend="add", seasonal="mul", seasonal_periods=period).fit(optimized=True)
       return np.asarray(fit.forecast(horizon), dtype=float)
   ```
3. **Expense Grid (`damped_trend` $\times$ `use_boxcox`)**: Loop `(damped, bc)` over `[False, True] x [False, True]`, fit `ExponentialSmoothing(exp_tr, trend="add", damped_trend=damped, seasonal="add", seasonal_periods=12, use_boxcox=bc).fit()`, and pick lowest out-of-sample MASE / AICc.

---

## Lesson 05 — AR, MA, and ARMA Models
1. **`AR(2)` Mean & Roots ($y_t = 1.0 + 0.5 y_{t-1} - 0.25 y_{t-2} + \varepsilon_t$)**:
   - Mean: $\mu = \frac{1.0}{1 - 0.5 + 0.25} = \frac{1.0}{0.75} = \frac{4}{3} \approx 1.333$.
   - Characteristic equation: $1 - 0.5z + 0.25z^2 = 0 \implies z = \frac{0.5 \pm \sqrt{0.25 - 1}}{0.5} = 1 \pm i\sqrt{3}$, with $|z| = \sqrt{1 + 3} = 2.0 > 1$ (stationary!).
   ```python
   def check_ar2_stationarity(c: float, phi1: float, phi2: float) -> tuple[float, bool]:
       mu = c / (1.0 - phi1 - phi2)
       roots = np.roots([-phi2, -phi1, 1.0])
       return float(mu), bool(np.all(np.abs(roots) > 1.0))
   ```
2. **YW vs. OLS Asymptotic Parity**: At $n=100$, Yule-Walker has slight finite-sample bias from Toeplitz tapering, whereas at $n=1000$, `np.max(np.abs(ar_yw.phi_ - ar_ols.phi_)) < 0.02`.
3. **BIC Model Selection on Same Effective Sample**:
   ```python
   from statsmodels.tsa.arima.model import ARIMA

   def select_arma_bic(y_train: np.ndarray, max_p: int = 3, max_q: int = 3) -> tuple[tuple[int, int], float]:
       best_order, best_bic = (0, 0), float("inf")
       for p in range(max_p + 1):
           for q in range(max_q + 1):
               fit = ARIMA(y_train, order=(p, 0, q)).fit()
               if fit.bic < best_bic:
                   best_order, best_bic = (p, q), float(fit.bic)
       return best_order, best_bic
   ```

---

## Lesson 06 — ARIMA, SARIMA, and SARIMAX
1. **Polynomial Expansion**:
   $$(1 - \phi_1 B)(1 - \Phi_1 B^{12}) = 1 - \phi_1 B - \Phi_1 B^{12} + \phi_1 \Phi_1 B^{13}$$
   Notice the $+ \phi_1 \Phi_1$ sign on $B^{13}$!
2. **SARIMA AIC Search (Fixed $d=1, D=1$)**:
   ```python
   from statsmodels.tsa.statespace.sarimax import SARIMAX

   def sarima_aic_search(y_train, pdq_list, PDQ_list) -> pd.DataFrame:
       rows = []
       for order in pdq_list:
           for s_order in PDQ_list:
               fit = SARIMAX(y_train, order=order, seasonal_order=s_order,
                             enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
               rows.append({"order": order, "seasonal_order": s_order, "AIC": fit.aic, "BIC": fit.bic})
       return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
   ```
3. **Deterministic Trend vs. Stochastic Integration**: Deterministic quadratic trend produces nearly constant-width forecast intervals ($\pm 1.96\hat{\sigma}$), whereas `ARIMA(1,1,1)(1,1,0)[12]` has integrated shocks whose forecast variance grows steadily with horizon $h$.

---

## Lesson 07 — VAR, VARX, Cointegration, and VECM
1. **Stability Check**: Fitting `ScratchVAR(p=2).fit(np.diff(fin_df[["revenue_usd", "expense_usd", "cash_flow_usd"]].to_numpy(), axis=0))` yields `max_eig_ < 1.0`.
2. **VAR Lag Selection by BIC**:
   ```python
   from statsmodels.tsa.api import VAR

   def select_var_lag_bic(Y_diff: np.ndarray, max_p: int = 6) -> tuple[int, float]:
       best_p, best_bic = 1, float("inf")
       for p in range(1, max_p + 1):
           fit = VAR(Y_diff).fit(p)
           if fit.bic < best_bic:
               best_p, best_bic = p, float(fit.bic)
       return best_p, best_bic
   ```
3. **Cointegrated VECM Simulation & Comparison**:
   ```python
   def simulate_vecm(T: int = 300, alpha: tuple[float, float] = (-0.25, 0.15), beta: float = 1.2, seed: int = 42) -> np.ndarray:
       rng = np.random.default_rng(seed)
       Y = np.zeros((T, 2), dtype=float)
       eps = rng.normal(0.0, 0.8, size=(T, 2))
       for t in range(1, T):
           z_prev = Y[t - 1, 0] - beta * Y[t - 1, 1]
           Y[t, 0] = Y[t - 1, 0] + alpha[0] * z_prev + eps[t, 0]
           Y[t, 1] = Y[t - 1, 1] + alpha[1] * z_prev + eps[t, 1]
       return Y
   ```

---

## Lesson 08 — Financial Volatility Modeling: ARCH and GARCH
1. **Unconditional Volatility & Half-Life ($\omega = 1.2\times 10^{-5}, \alpha=0.07, \beta=0.91$)**:
   - $\alpha + \beta = 0.98$, $\bar{\sigma}^2 = \frac{1.2\times 10^{-5}}{0.02} = 0.0006 \implies \bar{\sigma}_{\text{daily}} = \sqrt{0.0006} \approx 2.449\%$, annualized $\approx 2.449\% \times \sqrt{252} \approx 38.88\%$.
   - Half-life: $\frac{\ln(0.5)}{\ln(0.98)} \approx 34.31$ days.
2. **Engle ARCH-LM Test**:
   ```python
   from scipy.stats import chi2

   def check_arch_lm_effect(resid: np.ndarray, nlags: int = 5) -> tuple[float, float]:
       r2 = np.asarray(resid, dtype=float) ** 2
       n = len(r2) - nlags
       X = np.column_stack([np.ones(n)] + [r2[nlags - k - 1 : len(r2) - k - 1] for k in range(nlags)])
       y = r2[nlags:]
       beta, *_ = np.linalg.lstsq(X, y, rcond=None)
       sse_res = float(np.sum((y - X @ beta) ** 2))
       sse_tot = float(np.sum((y - np.mean(y)) ** 2))
       r_sq = 1.0 - sse_res / max(sse_tot, 1e-12)
       lm = float(n * r_sq)
       return lm, float(chi2.sf(lm, df=nlags))
   ```
3. **Filtered Historical Simulation 95% VaR Backtest**:
   ```python
   def fhs_var_exceedance(returns: np.ndarray, split_idx: int = 750, alpha: float = 0.05) -> float:
       g = ScratchGARCH11().fit(returns[:split_idx])
       q_emp = float(np.quantile(g.std_resid_, alpha))
       eps_all = returns - g.mu_ / g.scale
       sig_all = np.sqrt(ScratchGARCH11.filter_variance(eps_all, g.omega_, g.alpha_, g.beta_, np.var(returns[:split_idx])))
       var_te = (g.mu_ / g.scale) + q_emp * sig_all[split_idx:]
       return float(np.mean(returns[split_idx:] < var_te))
   ```

---

## Lesson 09 — Prophet and Additive Forecasting Models
1. **Fourier Parameter Count**: Annual ($P=365.25, N=10 \implies 20$) + weekly ($P=7, N=3 \implies 6$) = $26$ Fourier parameters. Since discrete daily observations sample at $\Delta t = 1$, Nyquist frequency is $0.5$ cycles/day, so harmonics $k/P > 0.5$ (i.e. $2N > P$) alias onto lower frequencies.
2. **Regularization Grid Tuning**:
   ```python
   def tune_additive_reg(t_tr, y_tr, t_val, y_val, trend_regs, seas_regs) -> tuple[float, float, float]:
       best = (trend_regs[0], seas_regs[0], float("inf"))
       for tr in trend_regs:
           for sr in seas_regs:
               m = ScratchAdditiveForecaster(trend_reg=tr, seas_reg=sr).fit(t_tr, y_tr)
               mae = float(np.mean(np.abs(y_val - m.predict(t_val))))
               if mae < best[2]:
                   best = (tr, sr, mae)
       return best
   ```
3. **Log-Additive + Duan Smearing Correction**: Fit `ScratchAdditiveForecaster` on `np.log(y_tr)`. Bias-corrected exponentiated forecast is `np.exp(yhat_log) * np.mean(np.exp(model.resid_))`, which captures multiplicative seasonal growth cleanly.

---

## Lesson 10 — ML Forecasting: Lag/Rolling Features with XGBoost & LightGBM
1. **Leakage Perturbation Test**: Mutating `s.iloc[-3:] = 0.0` leaves `X.iloc[:-3]` identical (`np.testing.assert_allclose(..., atol=1e-12)`).
2. **Direct Multi-Step XGBoost**:
   ```python
   from xgboost import XGBRegressor

   def direct_xgboost_forecast(y_train: pd.Series, horizon: int = 12) -> np.ndarray:
       X_all, _ = build_causal_features(y_train, lags=(1, 2, 3, 12), windows=(3, 12), diff_target=False)
       x_origin = X_all.iloc[[-1]]
       preds = np.empty(horizon, dtype=float)
       for h_step in range(1, horizon + 1):
           tgt = (y_train.shift(-h_step) - y_train).loc[X_all.index].dropna()
           mod = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, verbosity=0)
           mod.fit(X_all.loc[tgt.index], tgt)
           preds[h_step - 1] = float(y_train.iloc[-1] + mod.predict(x_origin)[0])
       return preds
   ```
3. **Linear-Detrended vs. Differenced XGBoost**: Linear-detrended XGBoost extrapolates the OLS slope globally while trees model stationary seasonal residuals, often yielding smoother long-horizon revenue forecasts than recursive first-differencing.

---

## Lesson 11 — Deep Learning Forecasting: LSTM, Multivariate, and Multi-Step
1. **Parameter Count (`d=3, H=32, horizon=6`)**:
   - `nn.LSTM`: $4(d H + H^2 + 2H) = 4(96 + 1024 + 64) = 4{,}736$ parameters.
   - `nn.Linear(32, 6)`: $32 \times 6 + 6 = 198$ parameters.
   - Total $= 4{,}934$ parameters.
2. **GRU Replacement**:
   ```python
   class MultivariateMultiStepGRU(nn.Module):
       def __init__(self, n_features: int, hidden_size: int = 32, horizon: int = 6):
           super().__init__()
           self.gru = nn.GRU(n_features, hidden_size, batch_first=True)
           self.head = nn.Linear(hidden_size, horizon)

       def forward(self, x: torch.Tensor) -> torch.Tensor:
           out, _ = self.gru(x)
           return self.head(out[:, -1, :])
   ```
   A GRU has $3(dH + H^2 + 2H) = 3{,}552$ recurrent parameters ($\approx 25\%$ fewer than LSTM) and converges comparably.
3. **RevIN-Style Per-Window Level Shift**: Subtracting `window_last = x_win[:, -1, 0:1]` from both input levels and target levels before LSTM encoding, and adding `window_last` back to output predictions, enables trend extrapolation on non-stationary `revenue_usd`.

---

## Lesson 12 — Walk-Forward Validation, Prediction Intervals, and Market Limitations
1. **Hand Split-Conformal Radius ($n_{\text{cal}} = 9, \alpha = 0.20$)**:
   - Rank $k = \lceil (9 + 1)(1 - 0.20) \rceil = \lceil 8.0 \rceil = 8$.
   - The 8th sorted residual in `[0.5, 1.2, 2.0, 2.5, 3.1, 4.0, 5.5, 6.0, 9.0]` is `6.0`.
2. **Sliding vs. Expanding Window**: Replace `window_type="expanding"` with `window_type="sliding"` and `min_train=48`; sliding windows adapt faster after regime shifts (`2020` shock) while expanding windows have lower parameter variance when relationships stay stationary.
3. **Adaptive Conformal Inference (ACI)**:
   ```python
   def adaptive_conformal_coverage(
       y_true: np.ndarray, y_pred: np.ndarray, init_res: np.ndarray, alpha: float = 0.20, gamma: float = 0.05
   ) -> float:
       alpha_t = alpha
       res_hist = list(np.abs(init_res))
       covered = []
       for yt, yp in zip(y_true, y_pred):
           q_lvl = float(np.clip(1.0 - alpha_t, 0.01, 0.99))
           rad = float(np.quantile(res_hist, q_lvl))
           err = 1.0 if abs(yt - yp) > rad else 0.0
           covered.append(1.0 - err)
           alpha_t = float(np.clip(alpha_t + gamma * (alpha - err), 0.001, 0.999))
           res_hist.append(abs(yt - yp))
       return float(np.mean(covered))
   ```
