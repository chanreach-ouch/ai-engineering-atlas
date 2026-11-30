# Known Issues & Environment Notes

1. **Optional Advanced Packages Not Installed Globally**:
   - The host Python 3.12 environment has core packages (`numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`, `statsmodels`, `xgboost`, `torch` CPU, `cv2`, `transformers`, `datasets`, `fastapi`, `optuna`, `shap`, `pytest`, `ruff`, `nbformat`, `nbclient`).
   - Optional packages (`plotly`, `lightgbm`, `catboost`, `torchvision`, `peft`, `pyspark`, `gymnasium`, `mlflow`) are listed in `requirements-advanced.txt` for installation inside a dedicated `.venv`.
   - **Mitigation**: Notebooks using optional packages provide pure-NumPy/PyTorch/Scikit-learn educational implementations first and guard optional library cells gracefully with clear `ImportError` messages so validation never silently fabricates results.

2. **PyTorch CPU in Current Host Environment**:
   - `torch` in the host Python is `2.13.0+cpu` (`torch.cuda.is_available() == False`), even though the machine has an NVIDIA GeForce RTX 4060 Laptop GPU.
   - **Mitigation**: All notebooks automatically detect `device = "cuda" if torch.cuda.is_available() else "cpu"` and default to lightweight CPU-safe batch/epoch sizes, while `README.md` and `requirements-advanced.txt` document CUDA PyTorch installation in a `.venv`.
