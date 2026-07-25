"""
s-dsCellNet: Spatiotemporal Cell-Cell Communication Framework
=============================================================
Main Pipeline

Usage:
    python pipeline.py --developing data/developing.h5ad \
                       --aging data/aging.h5ad \
                       --output results/

Reference:
    [Student Name] (2025). s-dsCellNet: A Spatiotemporal Framework
    for Cell-Cell Communication Network Inference in the Developing
    and Aging Brain Isocortex Using Spatial Transcriptomics.
    MSc Thesis, University of Dhaka.
"""

import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
import warnings
warnings.filterwarnings("ignore")

from .spatial_kernel  import build_spatial_graph, compute_spatial_kernel
from .gnn_encoder     import GNNEncoder, train_gnn, compute_receptivity
from .sde_model       import SDEModel, simulate_trajectories
from .optimal_transport import compute_ot, apply_spatial_constraint
from .utils           import (normalize_data, nnls_deconvolution,
                              compute_lr_score, compute_ccc_strength,
                              build_ccc_network, rewiring_analysis,
                              load_lr_database, save_results)


def run_sdscellnet(
    adata_dev,
    adata_aging,
    lr_pairs,
    output_dir    = "results/",
    k_neighbors   = 6,
    latent_dim    = 32,
    gnn_epochs    = 100,
    sde_steps     = [0.0, 0.5, 1.0],
    ot_reg        = 0.05,
    ot_n_samples  = 800,
    ccc_threshold = 60,
    verbose       = True,
):
    """
    Run the complete s-dsCellNet pipeline.

    Parameters
    ----------
    adata_dev    : AnnData — Developing brain spatial transcriptomics
                   (must have obsm['spatial'] with XY coordinates)
    adata_aging  : AnnData — Aging brain transcriptomics
    lr_pairs     : list of (ligand, receptor) tuples
    output_dir   : str — Directory to save results
    k_neighbors  : int — k-NN graph neighbors (default: 6)
    latent_dim   : int — GNN latent dimension (default: 32)
    gnn_epochs   : int — GNN training epochs (default: 100)
    sde_steps    : list — Time points for SDE simulation
    ot_reg       : float — Sinkhorn regularization (default: 0.05)
    ot_n_samples : int — OT subsampling size (default: 800)
    ccc_threshold: int — Percentile threshold for network edges
    verbose      : bool — Print progress

    Returns
    -------
    results : dict with keys:
        'ccc_dev'    — Developing CCC DataFrame
        'ccc_aging'  — Aging CCC DataFrame
        'rewiring'   — Rewiring analysis DataFrame
        'G_dev'      — Developing CCC network (networkx DiGraph)
        'G_aging'    — Aging CCC network (networkx DiGraph)
        'ot_plan'    — Spatially constrained OT plan
        'trajectories' — SDE trajectories
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Step 1: Normalization ─────────────────────────────────────────
    if verbose: print("\n[1/8] Normalizing data...")
    adata_dev   = normalize_data(adata_dev)
    adata_aging = normalize_data(adata_aging)

    # ── Step 2: Cell type deconvolution (Θ) ──────────────────────────
    if verbose: print("[2/8] Cell type deconvolution (NNLS)...")
    adata_dev   = nnls_deconvolution(adata_dev)
    adata_aging = nnls_deconvolution(adata_aging)

    # ── Step 3: Spatial graph + kernel ───────────────────────────────
    if verbose: print("[3/8] Building spatial graph...")
    W_dev,   sigma_dev   = build_spatial_graph(
        adata_dev,   k=k_neighbors, coords_key="spatial")
    W_aging, sigma_aging = build_spatial_graph(
        adata_aging, k=k_neighbors, coords_key="X_pca")

    adata_dev.uns["spatial_graph"]   = W_dev
    adata_aging.uns["spatial_graph"] = W_aging
    adata_dev.uns["sigma"]           = sigma_dev
    adata_aging.uns["sigma"]         = sigma_aging

    if verbose:
        print(f"   Developing σ = {sigma_dev:.2f} μm | "
              f"edges = {W_dev.nnz:,}")

    # ── Step 4: GNN encoder ───────────────────────────────────────────
    if verbose: print("[4/8] Training GNN encoder...")
    adata_dev   = train_gnn(adata_dev,   W_dev,
                            latent_dim=latent_dim,
                            epochs=gnn_epochs,
                            name="Developing")
    adata_aging = train_gnn(adata_aging, W_aging,
                            latent_dim=latent_dim,
                            epochs=gnn_epochs,
                            name="Aging")

    # ── Step 5: Cell receptivity h(dz/dt) ────────────────────────────
    if verbose: print("[5/8] Computing cell receptivity...")
    adata_dev   = compute_receptivity(adata_dev,   W_dev)
    adata_aging = compute_receptivity(adata_aging, W_aging)

    # ── Step 6: CCC_ij(t) = I_ij × S_ij × h(dz_j/dt) ────────────────
    if verbose: print("[6/8] Computing spatiotemporal CCC...")
    common_genes = list(set(adata_dev.var_names) &
                        set(adata_aging.var_names))
    valid_pairs  = [(l, r) for l, r in lr_pairs
                    if l in common_genes and r in common_genes]
    if verbose:
        print(f"   Valid L-R pairs: {len(valid_pairs)}/{len(lr_pairs)}")

    ccc_dev   = compute_ccc_strength(
        adata_dev,   W_dev,   valid_pairs, condition="Developing")
    ccc_aging = compute_ccc_strength(
        adata_aging, W_aging, valid_pairs, condition="Aging")

    # ── Step 7: SDE + Optimal Transport ──────────────────────────────
    if verbose: print("[7/8] SDE simulation + Optimal Transport...")
    sde = SDEModel(latent_dim=latent_dim)
    trajectories = simulate_trajectories(
        sde, adata_dev.obsm["X_latent"], t_steps=sde_steps)

    # NOTE: compute_ot() subsamples cells (n_samples) for tractability and
    # returns the transport plan T *together with* the indices (idx_d, idx_a)
    # of the cells that were actually sampled. Both pieces of information
    # are required downstream, so we must unpack all three return values —
    # passing the raw tuple into apply_spatial_constraint() would try to
    # multiply a tuple by a kernel matrix and crash.
    T, idx_d, idx_a = compute_ot(
        adata_dev.obsm["X_latent"],
        adata_aging.obsm["X_latent"],
        n_samples=ot_n_samples,
        reg=ot_reg
    )

    coords_dev_full = (adata_dev.obsm["spatial"]   if "spatial" in adata_dev.obsm
                        else adata_dev.obsm["X_pca"][:, :2])
    coords_aging_full = adata_aging.obsm["X_pca"][:, :2]

    # The spatial kernel must be computed on the SAME subsampled cells as T
    # (shape n_samples x n_samples), not on the full coordinate arrays —
    # otherwise the element-wise T * K multiplication in
    # apply_spatial_constraint() will fail with a shape mismatch.
    T_spatial = apply_spatial_constraint(
        T,
        coords_dev_full[idx_d],
        coords_aging_full[idx_a]
    )

    # ── Step 8: Network + rewiring analysis ──────────────────────────
    if verbose: print("[8/8] Building CCC networks + rewiring analysis...")
    G_dev   = build_ccc_network(ccc_dev,   threshold_pct=ccc_threshold)
    G_aging = build_ccc_network(ccc_aging, threshold_pct=ccc_threshold)
    rewiring = rewiring_analysis(ccc_dev, ccc_aging)

    # ── Save results ──────────────────────────────────────────────────
    save_results(
        output_dir, ccc_dev, ccc_aging, rewiring, T_spatial)

    if verbose:
        print(f"\n✅ s-dsCellNet complete!")
        print(f"   Developing interactions : {len(ccc_dev):,}")
        print(f"   Aging interactions      : {len(ccc_aging):,}")
        print(f"   Rewiring pairs          : {len(rewiring):,}")
        print(f"   Results saved to        : {output_dir}")

    return {
        "ccc_dev":      ccc_dev,
        "ccc_aging":    ccc_aging,
        "rewiring":     rewiring,
        "G_dev":        G_dev,
        "G_aging":      G_aging,
        "ot_plan":      T_spatial,
        "trajectories": trajectories,
    }


def main():
    parser = argparse.ArgumentParser(
        description="s-dsCellNet: Spatiotemporal CCC Framework")
    parser.add_argument("--developing", required=True,
                        help="Path to developing brain h5ad file")
    parser.add_argument("--aging",      required=True,
                        help="Path to aging brain h5ad file")
    parser.add_argument("--lr_db",      default="cellchatdb",
                        help="L-R database: cellchatdb | nichenet | liana")
    parser.add_argument("--output",     default="results/",
                        help="Output directory")
    parser.add_argument("--k",          type=int, default=6,
                        help="k-NN neighbors (default: 6)")
    parser.add_argument("--latent_dim", type=int, default=32,
                        help="GNN latent dimension (default: 32)")
    parser.add_argument("--epochs",     type=int, default=100,
                        help="GNN training epochs (default: 100)")
    parser.add_argument("--ot_samples", type=int, default=800,
                        help="OT subsampling size (default: 800)")
    args = parser.parse_args()

    print("=" * 60)
    print("  s-dsCellNet: Spatiotemporal CCC Framework")
    print("  University of Dhaka — Dept. of CSE")
    print("=" * 60)
    print(f"  Developing : {args.developing}")
    print(f"  Aging      : {args.aging}")
    print(f"  L-R DB     : {args.lr_db}")
    print(f"  Output     : {args.output}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    adata_dev   = sc.read_h5ad(args.developing)
    adata_aging = sc.read_h5ad(args.aging)
    print(f"  Developing : {adata_dev.n_obs:,} cells, "
          f"{adata_dev.n_vars:,} genes")
    print(f"  Aging      : {adata_aging.n_obs:,} cells, "
          f"{adata_aging.n_vars:,} genes")

    # Load L-R pairs
    lr_pairs = load_lr_database(args.lr_db)
    print(f"  L-R pairs  : {len(lr_pairs):,}")

    # Run pipeline
    results = run_sdscellnet(
        adata_dev   = adata_dev,
        adata_aging = adata_aging,
        lr_pairs    = lr_pairs,
        output_dir  = args.output,
        k_neighbors = args.k,
        latent_dim  = args.latent_dim,
        gnn_epochs  = args.epochs,
        ot_n_samples= args.ot_samples,
    )

    print(f"\n🎉 Done! Results in: {args.output}")


if __name__ == "__main__":
    main()
