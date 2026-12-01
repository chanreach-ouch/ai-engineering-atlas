# Module 08 Exercise Solutions

Complete reference solutions for Section 11 exercises across `01`–`12`.

## Lesson 01 — Perceptron & ANNs
- `OR` gate (`y = [-1, 1, 1, 1]`): `ScratchPerceptron(lr=0.2).fit(X_logic, y)` converges cleanly (`w_ > 0, b_ < 0`).
- Linear layer collapse: $W_2(W_1 x + b_1) + b_2 = (W_2 W_1) x + (W_2 b_1 + b_2) = W' x + b'$.

## Lesson 02 — MLP Forward & Computational Graphs
- `[128, 256, 128, 10]`: `(128*256+256) + (256*128+128) + (128*10+10) = 33,024 + 32,896 + 1,290 = 67,210`.

## Lesson 03 — Backpropagation & Autodiff
- `L = (a + b) * (a + 2)` at `a=3, b=1`: `dL/da = (a+2) + (a+b) = 5 + 4 = 9`, `dL/db = a + 2 = 5`.
- Softmax CE gradient: `probs = softmax(Z2); probs[np.arange(B), y_idx] -= 1.0; dZ2 = probs / B`.

## Lesson 04 — Activations & Losses
- `sigmoid(0) = 0.5`, `sigmoid'(0) = 0.25`, `tanh(0) = 0.0`, `tanh'(0) = 1.0`.
```python
def scratch_huber(preds, targets, delta=1.0):
    err = preds - targets
    abs_e = np.abs(err)
    loss = np.mean(np.where(abs_e <= delta, 0.5 * err**2, delta * (abs_e - 0.5 * delta)))
    grad = np.where(abs_e <= delta, err, delta * np.sign(err)) / preds.size
    return float(loss), grad
```

## Lesson 05 — Weight Initialization
- Biases are additive constants shifted per neuron; asymmetric random weights break identical gradient flow across neurons even with zero biases.

## Lesson 06 — Regularization & Normalization
```python
class ScratchRMSNorm:
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.gamma = np.ones(dim)
        self.eps = eps

    def forward(self, X: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(X ** 2, axis=-1, keepdims=True) + self.eps)
        return self.gamma * (X / rms)
```

## Lesson 07 — Optimizers & Schedulers
- `warmup_cosine_lr(0, 200, 25, 1e-3, 1e-5)`: `1e-3 * (1/25) = 4e-5`; at `step=25`: `1e-3`; at `step=112`: `~5.05e-4`.

## Lesson 08 — PyTorch Tensors & Autograd
- $f(x, y) = x^2 y + \\sin(y)$ at $(2, 0)$: $\\partial f / \\partial x = 2xy = 0$, $\\partial f / \\partial y = x^2 + \\cos(y) = 4 + 1 = 5$.

## Lesson 09 — Dataset, DataLoader & nn.Module
- Replacing `nn.ModuleList` with plain Python `list` hides submodules from `model.parameters()`, returning `0` parameters for that list!

## Lesson 10 — Training Loops & Early Stopping
- `opt.zero_grad(set_to_none=True)` sets `.grad` references to `None` rather than writing zeros over memory buffers, saving memory bandwidth.

## Lesson 11 — Mixed Precision & Efficiency
- Track `window_count = min(accum_steps, total_batches - window_start)` and divide `loss / window_count` so the final partial window is scaled accurately.

## Lesson 12 — Transfer Learning
- Set `for p in ft_net.backbone[0].parameters(): p.requires_grad = False` to freeze only layer 0 while keeping deeper layers trainable.
