# Module 07 — Time-Series and Financial Forecasting

## Overview
Covers classical statistical time-series forecasting, econometric volatility & multivariate cointegration models, ML/DL feature-based forecasting, strict walk-forward validation, probabilistic prediction intervals, and financial risk limitations. Every complex model is benchmarked against **naive and seasonal-naive baselines**!

## Prerequisites
- [Module 02 — Probability & Statistics](../02_Probability_and_Statistics/README.md)
- [Module 04 — Supervised Machine Learning](../04_Supervised_Machine_Learning/README.md)

## Recommended Study Order
1. [01_Time_Series_Fundamentals_Trends_Seasonality_Noise.ipynb](01_Time_Series_Fundamentals_Trends_Seasonality_Noise.ipynb)
2. [02_Stationarity_ADF_KPSS_and_Decomposition.ipynb](02_Stationarity_ADF_KPSS_and_Decomposition.ipynb)
3. [03_ACF_PACF_and_Naive_Baselines.ipynb](03_ACF_PACF_and_Naive_Baselines.ipynb)
4. [04_Moving_Averages_Exponential_Smoothing_HoltWinters.ipynb](04_Moving_Averages_Exponential_Smoothing_HoltWinters.ipynb)
5. [05_AR_MA_and_ARMA_Models.ipynb](05_AR_MA_and_ARMA_Models.ipynb)
6. [06_ARIMA_SARIMA_and_SARIMAX.ipynb](06_ARIMA_SARIMA_and_SARIMAX.ipynb)
7. [07_VAR_VARX_Cointegration_and_VECM.ipynb](07_VAR_VARX_Cointegration_and_VECM.ipynb)
8. [08_Financial_Volatility_ARCH_and_GARCH.ipynb](08_Financial_Volatility_ARCH_and_GARCH.ipynb)
9. [09_Prophet_and_Additive_Forecasting_Models.ipynb](09_Prophet_and_Additive_Forecasting_Models.ipynb)
10. [10_ML_Forecasting_Lags_Rolling_XGBoost_LightGBM.ipynb](10_ML_Forecasting_Lags_Rolling_XGBoost_LightGBM.ipynb)
11. [11_Deep_Learning_Forecasting_LSTM_Multivariate_MultiStep.ipynb](11_Deep_Learning_Forecasting_LSTM_Multivariate_MultiStep.ipynb)
12. [12_Walk_Forward_Validation_Intervals_and_Risk_Limitations.ipynb](12_Walk_Forward_Validation_Intervals_and_Risk_Limitations.ipynb)
13. [13_Mini_Project_Financial_Forecasting_and_Risk_Analytics.ipynb](13_Mini_Project_Financial_Forecasting_and_Risk_Analytics.ipynb)

## Learning Objectives
- Diagnose trends, seasonality, cycles, stationarity (ADF + KPSS), and ACF/PACF signatures.
- Implement Naive, Seasonal Naive, Exponential Smoothing (Holt-Winters), AR(p), and lag-based ML forecasters from scratch and in `statsmodels` / `xgboost` / `torch`.
- Model volatility clustering (`ARCH`/`GARCH`), multivariate `VAR`, and cointegration (`VECM`).
- Evaluate with **MASE**, RMSE, MAE, pinball quantile loss, and strict **walk-forward validation** without future leakage.
- Understand structural uncertainty and why financial forecasting models carry **zero guarantee of market profitability**.

## Completion Checklist
- [ ] Completed Lessons 01–12 and exercises
- [ ] Completed Financial Forecasting & Risk Analytics Mini-Project (`13_Mini_Project_Financial_Forecasting_and_Risk_Analytics.ipynb`)
- [ ] Passed Module 07 Assessment
