# Module 07 Assessment Solutions

1. **ADF + KPSS**: Both tests agree the series is **non-stationary** (contains a stochastic trend/unit root). Apply first-order differencing $\\Delta y_t = y_t - y_{t-1}$ (or seasonal differencing / log-return transformation) and re-test.
2. **MASE vs MAPE**:
   - $\\text{MASE} = \\frac{\\text{MAE}_{\\text{model}}}{\\frac{1}{n-m}\\sum_{t=m+1}^n |y_t - y_{t-m}|}$; $\\text{MASE} < 1$ beats seasonal naive.
   - $\\text{MAPE} = \\frac{100}{n}\\sum \\frac{|y_t - \\hat{y}_t|}{|y_t|}$ blows up to $\\infty$ when $y_t \\approx 0$ (e.g., net cash flow crossing zero) and asymmetrically penalizes over-forecasts more than under-forecasts.
3. **ACF vs PACF**:
   - `AR(p)`: ACF decays exponentially/oscillates toward zero; PACF cuts off sharply after lag $p$.
   - `MA(q)`: ACF cuts off sharply after lag $q$; PACF decays exponentially/oscillates toward zero.
4. **Lag Leakage & CV**: `rolling(7).mean()` without `.shift(1)` includes $y_t$ itself to predict $y_t$ (or leaks target info at $t$). Random K-Fold leaks future temporal regimes (`t+1` used to predict `t`); use expanding/sliding walk-forward validation.
5. **GARCH & Market Limits**: $\\sigma_t^2 = \\omega + \\alpha \\varepsilon_{t-1}^2 + \\beta \\sigma_{t-1}^2$ captures volatility persistence when $\\alpha + \\beta$ is near (but $<$) $1$. Financial profitability is never guaranteed due to non-stationary regime shifts, transaction costs/slippage, low signal-to-noise ratio, and adaptive market competition.
