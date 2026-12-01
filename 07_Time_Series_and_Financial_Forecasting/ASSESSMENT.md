# Module 07 Assessment — Time-Series and Financial Forecasting

1. **Stationarity Diagnosis (20 pts)**: What does it mean if ADF fails to reject the unit-root null ($p = 0.42$) AND KPSS rejects stationarity ($p = 0.01$)? What transformation should you test next?
2. **Naive & MASE Baselines (20 pts)**: Define Mean Absolute Scaled Error (MASE) against a seasonal-naive benchmark. Why can MAPE explode or mislead on intermittent/near-zero cash flows?
3. **ACF vs PACF Identification (20 pts)**: Distinguish the theoretical ACF/PACF decay vs sharp cutoff patterns for an `AR(2)` vs an `MA(1)` process.
4. **Preventing Leakage in ML Lag Features (20 pts)**: Explain why computing `df["rolling_mean_7"] = df["y"].rolling(7).mean()` vs `df["y"].shift(1).rolling(7).mean()` matters for forecasting, and why standard K-Fold CV fails on time series.
5. **Financial Volatility & Market Limitations (20 pts)**: Explain how `GARCH(1,1)` models volatility clustering ($\alpha + \beta < 1$) and state three reasons historical backtest accuracy does not guarantee live financial profitability.
