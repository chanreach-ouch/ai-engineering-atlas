# Technical Cheatsheets — AI Engineering: Zero to Advanced

## 1. Linear Algebra & Calculus Essentials
- **Dot product**: $u^\top v = \sum_i u_i v_i = \|u\|_2 \|v\|_2 \cos\theta$
- **Matrix-vector derivative**: $\nabla_x (w^\top x) = w$; $\nabla_x (x^\top A x) = (A + A^\top)x$
- **Normal equation (Ridge)**: $\hat{w} = (X^\top X + \lambda I)^{-1} X^\top y$
- **SVD**: $X = U \Sigma V^\top$, condition number $\kappa(X) = \sigma_{\max} / \sigma_{\min}$

## 2. Core Loss Functions
| Task | Loss | Formula |
| :--- | :--- | :--- |
| Regression | MSE | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ |
| Regression (robust) | MAE | $\frac{1}{n}\sum |y_i - \hat{y}_i|$ |
| Binary Classification | BCE | $-\frac{1}{n}\sum [y_i \log p_i + (1-y_i)\log(1-p_i)]$ |
| Multiclass / LM | Cross-Entropy | $-\frac{1}{n}\sum \log p_{i, y_i}$ |

## 3. Evaluation Metric Selection Guide
- **Regression with outliers**: MAE, Huber loss, median absolute error.
- **Imbalanced binary classification (fraud/default)**: PR-AUC, F1, precision@k, expected business cost, Brier score (not raw accuracy!).
- **Time series**: Compare RMSE/MAE/MASE against Naive & Seasonal Naive (`y_t - y_{t-m}`).
- **OCR**: Character Error Rate (CER) and Word Error Rate (WER) via Levenshtein distance.
- **Language Modeling**: Cross-entropy loss and Perplexity ($\exp(\text{CE})$).

## 4. PyTorch Training Loop Checklist
1. `model.train()`, zero gradients (`optimizer.zero_grad(set_to_none=True)`).
2. Forward pass $\rightarrow$ loss $\rightarrow$ `loss.backward()` $\rightarrow$ optional `clip_grad_norm_` $\rightarrow$ `optimizer.step()`.
3. `model.eval()` + `with torch.no_grad():` for validation; track best checkpoint by validation metric.
4. Set `seed = 42` and `device = "cuda" if torch.cuda.is_available() else "cpu"`.
