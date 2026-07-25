"""
spatial_kernel.py
=================
Gaussian spatial constraint kernel for s-dsCellNet.

Core equation:
    S_ij = exp(-d²_ij / σ²)

where d_ij is Euclidean distance between cells i and j,
and σ is automatically set to the 25th percentile of
pairwise distances.
"""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist


def build_spatial_graph(adata, k=6, coords_key="spatial"):
    """
    Build sparse k-NN spatial graph with Gaussian kernel weights.

    Parameters
    ----------
    adata      : AnnData — annotated data object
    k          : int — number of nearest neighbors (default: 6)
    coords_key : str — key in adata.obsm for spatial coordinates

    Returns
    -------
    W     : scipy.sparse.csr_matrix — sparse spatial weight matrix
    sigma : float — spatial bandwidth (25th percentile of distances)

    Notes
    -----
    Memory: sparse k-NN requires O(S·k) vs O(S²) for dense matrix.
    For S=7748, k=6: ~1.2 MB vs ~10 GB for dense.
    """
    # Get spatial coordinates
    if coords_key in adata.obsm:
        coords = adata.obsm[coords_key]
    else:
        # Fallback to PCA if spatial not available
        print(f"   Warning: '{coords_key}' not found, using X_pca[:,:2]")
        coords = adata.obsm["X_pca"][:, :2]

    if coords.shape[1] > 2:
        coords = coords[:, :2]  # Use first 2 dims only

    S = len(coords)

    # ── Adaptive bandwidth σ ──────────────────────────────────────────
    # Sample pairwise distances for large datasets
    if S > 2000:
        idx = np.random.choice(S, 2000, replace=False)
        sample = coords[idx]
    else:
        sample = coords

    D_sample = cdist(sample, sample, metric="euclidean")
    D_upper  = D_sample[np.triu_indices_from(D_sample, k=1)]
    sigma    = float(np.percentile(D_upper, 25))

    if sigma < 1e-8:
        sigma = 1.0  # Fallback for normalized coordinates

    # ── k-NN graph ────────────────────────────────────────────────────
    nbrs = NearestNeighbors(n_neighbors=k+1, metric="euclidean",
                             n_jobs=-1).fit(coords)
    distances, indices = nbrs.kneighbors(coords)

    # Remove self-loops (first column is self with distance 0)
    distances = distances[:, 1:]
    indices   = indices[:, 1:]

    # ── Gaussian kernel weights ───────────────────────────────────────
    weights = np.exp(-(distances**2) / (sigma**2))

    # Build sparse matrix
    row_idx = np.repeat(np.arange(S), k)
    col_idx = indices.flatten()
    data    = weights.flatten()

    W = csr_matrix((data, (row_idx, col_idx)), shape=(S, S))

    return W, sigma


def compute_spatial_kernel(coords_i, coords_j, sigma):
    """
    Compute Gaussian spatial kernel between two sets of coordinates.

    K(s, s') = exp(-||Y_s - Y_s'||² / σ²)

    Parameters
    ----------
    coords_i : np.ndarray (N_i, 2) — coordinates of cells i
    coords_j : np.ndarray (N_j, 2) — coordinates of cells j
    sigma    : float — bandwidth parameter

    Returns
    -------
    K : np.ndarray (N_i, N_j) — kernel matrix with values in [0, 1]
    """
    D = cdist(coords_i, coords_j, metric="euclidean")
    K = np.exp(-(D**2) / (sigma**2))
    return K


def get_sigma(adata, coords_key="spatial", percentile=25):
    """
    Automatically compute adaptive spatial bandwidth σ.

    Parameters
    ----------
    adata       : AnnData
    coords_key  : str — obsm key for spatial coordinates
    percentile  : int — percentile of pairwise distances (default: 25)

    Returns
    -------
    sigma : float — adaptive bandwidth
    """
    coords = adata.obsm.get(coords_key,
                             adata.obsm.get("X_pca")[:, :2])
    S = len(coords)
    if S > 2000:
        idx    = np.random.choice(S, 2000, replace=False)
        coords = coords[idx]

    D = cdist(coords, coords, metric="euclidean")
    D_upper = D[np.triu_indices_from(D, k=1)]
    return float(np.percentile(D_upper, percentile))


def compute_morans_i(values, W_sparse):
    """
    Compute Moran's I spatial autocorrelation statistic.

    I = (n / W_sum) × (z^T W z) / (z^T z)

    where z = values - mean(values).

    Parameters
    ----------
    values   : np.ndarray (S,) — scalar values per cell
    W_sparse : scipy.sparse matrix (S, S) — spatial weight matrix

    Returns
    -------
    I     : float — Moran's I statistic (>0: clustered, 0: random)
    """
    n     = len(values)
    z     = values - values.mean()
    W     = W_sparse.toarray()
    W_sum = W.sum()

    numerator   = n * float(z @ W @ z)
    denominator = W_sum * float(z @ z)
    I = numerator / (denominator + 1e-10)
    return I
