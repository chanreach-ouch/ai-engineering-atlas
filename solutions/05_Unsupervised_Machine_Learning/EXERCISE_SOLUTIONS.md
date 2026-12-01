# Module 05 Exercise Solutions

Complete solutions for Section 11 exercises across `01`–`10`.

## Lesson 01 — Distance Metrics
```python
def pairwise_mahalanobis(X: np.ndarray, cov_inv: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(cov_inv)
    whitener = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T
    Xw = X @ whitener
    sq = np.sum(Xw ** 2, axis=1, keepdims=True) + np.sum(Xw ** 2, axis=1, keepdims=True).T - 2.0 * (Xw @ Xw.T)
    return np.sqrt(np.maximum(sq, 0.0))
```

## Lesson 02 — K-Means & K-Means++
```python
from scipy.spatial.distance import cdist

def scratch_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    D = cdist(X, X)
    unique_lbls = np.unique(labels)
    scores = []
    for i in range(len(X)):
        same = labels == labels[i]
        a = np.sum(D[i, same]) / max(np.sum(same) - 1, 1)
        b = min(np.mean(D[i, labels == k]) for k in unique_lbls if k != labels[i])
        scores.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(scores))
```

## Lesson 03 — Hierarchical Clustering
- For Ward linkage in `scratch_agglomerative`: track cluster centroids $\\mu_i, \\mu_j$ and sizes $n_i, n_j$, choosing pair minimizing $\\frac{n_i n_j}{n_i + n_j} \\|\\mu_i - \\mu_j\\|_2^2$.

## Lesson 04 — DBSCAN & HDBSCAN
```python
from scipy.spatial import cKDTree

def kdtree_dbscan(X, eps=0.2, min_samples=5):
    tree = cKDTree(X)
    neighbors = tree.query_ball_tree(tree, r=eps)
    # identical BFS expansion over `neighbors` list
```

## Lesson 05 — GMM & EM
```python
def gmm_predict_proba(model, X):
    from scipy.special import logsumexp
    log_p = np.column_stack([
        np.log(model.weights_[k] + 1e-12) + log_gaussian_pdf(X, model.means_[k], model.covariances_[k])
        for k in range(model.K)
    ])
    return np.exp(log_p - logsumexp(log_p, axis=1, keepdims=True))
```

## Lesson 06 — PCA
```python
def pca_whiten(X: np.ndarray, n_components: int) -> np.ndarray:
    pca = ScratchPCA(n_components=n_components).fit(X)
    Z = pca.transform(X)
    return Z / np.sqrt(pca.explained_variance_)
```

## Lesson 07 — ICA
- When both sources are independent Gaussians, their joint density is spherically symmetric after whitening; every orthogonal rotation leaves the distribution unchanged, so ICA cannot distinguish the mixing axes.

## Lesson 08 — t-SNE & UMAP
- Student-$t$ ($1/(1+d^2)$) decays polynomially rather than exponentially ($e^{-d^2}$), allowing moderate distances in high-D to map to larger separations in 2D without excessive crowding pressure.

## Lesson 09 — Anomaly Detection
```python
# Evaluate LOF(novelty=True) trained on clean normal samples only:
# lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_train_normal)
# scores = -lof.decision_function(X_test)
```

## Lesson 10 — Association Rules
- `{butter} -> {bread}`: `supp({butter, bread}) = 2/8 = 0.25`, `supp({butter}) = 2/8 = 0.25`, `conf = 0.25 / 0.25 = 1.0`, `supp({bread}) = 4/8 = 0.50`, `lift = 1.0 / 0.50 = 2.0`.
