"""
optimal_transport.py
====================
Spatially constrained Optimal Transport for s-dsCellNet.

Core equations:
    T* = argmin_{T≥0} Σ T_ss' · C_ss'    s.t. T·1=μ, T^T·1=ν
    T̃_ss' = T*_ss' · K(||Y_s - Y_s'||)
    Θ_{t+1} = Θ_t · T̃^T
"""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler

try:
    import ot
    HAS_POT = True
except ImportError:
    HAS_POT = False
    print("Warning: POT not found. Install with: pip install POT")


def compute_ot(Z_dev, Z_aging, n_samples=800, reg=0.05):
    """
    Compute entropic optimal transport plan between cell states.

    Uses Sinkhorn algorithm with entropic regularization for
    computational tractability.

    Parameters
    ----------
    Z_dev    : np.ndarray (S_dev, K)   — developing latent states
    Z_aging  : np.ndarray (S_aging, K) — aging latent states
    n_samples: int   — subsampling size (default: 800)
    reg      : float — Sinkhorn regularization ε (default: 0.05)

    Returns
    -------
    T : np.ndarray (n_samples, n_samples) — transport plan
    """
    if not HAS_POT:
        raise ImportError("Please install POT: pip install POT")

    # Subsample for memory efficiency
    S_dev   = len(Z_dev)
    S_aging = len(Z_aging)
    n_d = min(n_samples, S_dev)
    n_a = min(n_samples, S_aging)

    np.random.seed(42)
    idx_d = np.random.choice(S_dev,   n_d, replace=False)
    idx_a = np.random.choice(S_aging, n_a, replace=False)

    Z_d = Z_dev[idx_d].astype(np.float64)
    Z_a = Z_aging[idx_a].astype(np.float64)

    # Cost matrix: squared Euclidean distance in latent space
    C = cdist(Z_d, Z_a, metric="sqeuclidean")
    C = C / C.max()  # Normalize to [0, 1]

    # Uniform marginals
    mu = np.ones(n_d)  / n_d
    nu = np.ones(n_a)  / n_a

    # Sinkhorn optimal transport
    T = ot.sinkhorn(mu, nu, C, reg=reg, numItermax=1000,
                    stopThr=1e-9, warn=False)

    # Check mass conservation
    mass = T.sum()
    print(f"   OT plan: {T.shape} | mass: {mass:.4f}")

    return T, idx_d, idx_a


def apply_spatial_constraint(T, coords_dev, coords_aging,
                              sigma_ot=0.3):
    """
    Apply spatial constraint to OT plan:
        T̃_ss' = T_ss' · K(||Y_s - Y_s'||)

    Parameters
    ----------
    T           : np.ndarray — OT transport plan
    coords_dev  : np.ndarray (N_d, 2) — developing coordinates
    coords_aging: np.ndarray (N_a, 2) — aging coordinates
    sigma_ot    : float — spatial bandwidth for OT kernel

    Returns
    -------
    T_spatial : np.ndarray — spatially constrained transport plan
    """
    # Normalize coordinates to [0,1]
    scaler = MinMaxScaler()
    all_coords  = np.vstack([coords_dev, coords_aging])
    all_normed  = scaler.fit_transform(all_coords)
    C_dev_norm  = all_normed[:len(coords_dev)]
    C_aging_norm= all_normed[len(coords_dev):]

    # Compute spatial kernel
    D = cdist(C_dev_norm, C_aging_norm, metric="euclidean")
    K = np.exp(-(D**2) / (sigma_ot**2))

    # Element-wise multiplication
    T_spatial = T * K

    # Row normalize (maintain valid marginals)
    row_sums = T_spatial.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    T_spatial = T_spatial / row_sums

    print(f"   Spatially constrained T̃: {T_spatial.shape}")
    print(f"   σ_OT = {sigma_ot} | mass: {T_spatial.sum():.4f}")

    return T_spatial


def predict_future_proportions(Theta, T_spatial):
    """
    Predict future cell type proportions:
        Θ_{t+1} = Θ_t · T̃^T

    Parameters
    ----------
    Theta     : np.ndarray (S, K) — current cell type proportions
    T_spatial : np.ndarray (N, N) — spatially constrained OT plan

    Returns
    -------
    Theta_pred : np.ndarray (N, K) — predicted future proportions
    """
    # Subset Theta to sampled cells
    n = T_spatial.shape[0]
    if len(Theta) > n:
        idx = np.random.choice(len(Theta), n, replace=False)
        Theta_sub = Theta[idx]
    else:
        Theta_sub = Theta

    # Predict: Θ_{t+1} = Θ_t · T̃^T
    Theta_pred = Theta_sub.T @ T_spatial
    Theta_pred = Theta_pred.T

    # Normalize rows
    row_sums = Theta_pred.sum(axis=1, keepdims=True)
    Theta_pred = Theta_pred / (row_sums + 1e-8)

    return Theta_pred
