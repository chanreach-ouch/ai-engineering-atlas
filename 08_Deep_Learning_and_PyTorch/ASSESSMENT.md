# Module 08 Assessment — Deep Learning and PyTorch

1. **Backpropagation Matrix Shapes (20 pts)**: For a linear layer $Y = X W + b$ with $X \\in \\mathbb{R}^{B \\times d_{\\text{in}}}$, $W \\in \\mathbb{R}^{d_{\\text{in}} \\times d_{\\text{out}}}$, and upstream gradient $\\frac{\\partial L}{\\partial Y} = G \\in \\mathbb{R}^{B \\times d_{\\text{out}}}$, derive exact matrix expressions for $\\frac{\\partial L}{\\partial W}$, $\\frac{\\partial L}{\\partial b}$, and $\\frac{\\partial L}{\\partial X}$.
2. **Xavier vs He Initialization (20 pts)**: Why does Xavier variance $1 / d_{\\text{in}}$ shrink activations across deep ReLU layers while He initialization $2 / d_{\\text{in}}$ preserves variance?
3. **BatchNorm vs LayerNorm (20 pts)**: Compare normalization axes, train vs `model.eval()` behavior, and why Transformers prefer LayerNorm over BatchNorm.
4. **PyTorch Training Bugs (20 pts)**: Identify three bugs in a PyTorch loop missing `optimizer.zero_grad()`, `model.eval()` + `torch.no_grad()`, and passing `sigmoid(logits)` into `BCEWithLogitsLoss`.
5. **Dropout Train vs Eval (20 pts)**: Explain inverted dropout scaling `1 / (1 - p)` during training so no scaling is needed at inference.
