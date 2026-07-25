"""
s-dsCellNet: Spatiotemporal Cell-Cell Communication Framework
===============================================================
MSc Thesis — Department of Computer Science and Engineering,
University of Dhaka.

Public API
----------
    run_sdscellnet   — run the full 8-stage pipeline
    GNNEncoder       — Graph Neural Network encoder
    SDEModel         — Stochastic Differential Equation model
    build_spatial_graph, compute_spatial_kernel — spatial constraint utils
    compute_ot, apply_spatial_constraint        — optimal transport utils
"""

from .pipeline import run_sdscellnet, main
from .gnn_encoder import GNNEncoder, train_gnn, compute_receptivity
from .sde_model import SDEModel, simulate_trajectories
from .spatial_kernel import build_spatial_graph, compute_spatial_kernel
from .optimal_transport import compute_ot, apply_spatial_constraint
from .utils import (
    normalize_data,
    nnls_deconvolution,
    compute_lr_score,
    compute_ccc_strength,
    build_ccc_network,
    rewiring_analysis,
    load_lr_database,
    save_results,
)

__version__ = "0.1.0"

__all__ = [
    "run_sdscellnet",
    "main",
    "GNNEncoder",
    "train_gnn",
    "compute_receptivity",
    "SDEModel",
    "simulate_trajectories",
    "build_spatial_graph",
    "compute_spatial_kernel",
    "compute_ot",
    "apply_spatial_constraint",
    "normalize_data",
    "nnls_deconvolution",
    "compute_lr_score",
    "compute_ccc_strength",
    "build_ccc_network",
    "rewiring_analysis",
    "load_lr_database",
    "save_results",
]
