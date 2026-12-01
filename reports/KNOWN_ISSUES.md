# Known Issues & Environment Notes

1. **Optional Advanced Packages Not Installed Globally (`requirements-advanced.txt`)**:
   - The host Python 3.12 environment has core packages (`numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`, `statsmodels`, `xgboost`, `torch` CPU, `cv2`, `transformers`, `datasets`, `tokenizers`, `fastapi`, `httpx`, `pydantic`, `optuna`, `shap`, `pyarrow`, `pytest`, `ruff`, `nbformat`, `nbclient`).
   - Optional packages (`plotly`, `lightgbm`, `catboost`, `torchvision`, `peft`, `pyspark`, `gymnasium`, `mlflow`, `prophet`, `arch`, `faiss-cpu`, `rank-bm25`, `imbalanced-learn`, `lime`, `umap-learn`) are documented in `requirements-advanced.txt`.
   - **Resolution**: Every core algorithm has a full from-scratch NumPy/PyTorch/Pure-Python implementation with optional library integrations cleanly guarded via `try/except ImportError`.

2. **PyTorch CPU in Default Host Environment**:
   - Host Python runs `torch 2.13.0+cpu` (`cuda: False`). All training notebooks automatically use `device = "cuda" if torch.cuda.is_available() else "cpu"` and lightweight CPU-safe configurations.

3. **Windows Standard Sandbox Socketpair Restriction (`ZMQ` / `TestClient`)**:
   - `nbclient` ZMQ port binding and `starlette.testclient.TestClient` (`asyncio` Proactor `socketpair()`) hang inside restricted sandboxes.
   - **Resolution**: `scripts/validate_notebooks.py --execute` runs isolated `IPython.core.interactiveshell.InteractiveShell` subprocesses by default (`--nbclient` kept optional), and FastAPI notebooks demonstrate in-process ASGI validation via `course_utils.call_asgi()` cleanly with zero sockets.
