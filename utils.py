"""
utils.py
========
Utility functions for s-dsCellNet pipeline.

Includes: normalization, NNLS deconvolution, L-R scoring,
CCC aggregation, network construction, rewiring analysis.
"""

import numpy as np
import pandas as pd
import scanpy as sc
import networkx as nx
from scipy.sparse import issparse
from scipy.optimize import nnls


# ── Data preprocessing ────────────────────────────────────────────────────

def normalize_data(adata, target_sum=1e4, n_top_genes=2000):
    """
    Standard single-cell normalization pipeline.

    Steps: library-size normalize → log1p → HVG selection → PCA

    Parameters
    ----------
    adata       : AnnData
    target_sum  : float — normalization target (default: 10,000)
    n_top_genes : int   — number of HVGs (default: 2,000)

    Returns
    -------
    adata : AnnData — with normalized data in layers['lognorm']
    """
    # Store raw counts
    adata.layers["counts"] = adata.X.copy()

    # Library-size normalization + log1p
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()

    # HVG selection
    sc.pp.highly_variable_genes(
        adata, n_top_genes=n_top_genes, flavor="seurat_v3")

    # Scale and PCA
    sc.pp.scale(adata, max_value=10)
    sc.pp.pca(adata, n_comps=30)

    # Leiden clustering for cell type annotation
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
    sc.tl.leiden(adata, resolution=0.5)
    sc.tl.umap(adata)

    return adata


def nnls_deconvolution(adata, chunk_size=500):
    """
    Non-Negative Least Squares cell type deconvolution.

    Solves: Θ_s = argmin ||x*_s - Σ_k θ_sk·μ_k||²
                  s.t. θ_sk ≥ 0, Σ_k θ_sk = 1

    Parameters
    ----------
    adata      : AnnData — with 'leiden' in obs and lognorm in layers
    chunk_size : int — batch size for memory efficiency

    Returns
    -------
    adata : AnnData — with obsm['Theta'] and uns['cell_types'] added
    """
    X = adata.layers.get("lognorm", adata.X)
    if issparse(X): X = X.toarray()
    X = np.nan_to_num(X.astype(np.float32))

    # Compute cluster mean signatures
    cell_types = sorted(adata.obs["cell_type"].unique()
                        if "cell_type" in adata.obs.columns
                        else [str(c) for c in adata.obs["leiden"].unique()])
    K = len(cell_types)
    G = X.shape[1]

    signatures = np.zeros((K, G), dtype=np.float32)
    ct_col = "cell_type" if "cell_type" in adata.obs.columns else "leiden"
    for k, ct in enumerate(cell_types):
        mask = adata.obs[ct_col] == ct
        signatures[k] = X[mask].mean(axis=0)

    # NNLS per spot in chunks
    S = X.shape[0]
    Theta = np.zeros((S, K), dtype=np.float32)

    for start in range(0, S, chunk_size):
        end = min(start + chunk_size, S)
        for s in range(start, end):
            theta_s, _ = nnls(signatures.T, X[s])
            total = theta_s.sum()
            Theta[s] = theta_s / (total + 1e-8)

    adata.obsm["Theta"]      = Theta
    adata.uns["cell_types"]  = cell_types
    print(f"   Deconvolution: Θ shape = {Theta.shape}")
    return adata


# ── L-R interaction scoring ───────────────────────────────────────────────

def compute_lr_score(adata, ligand, receptor):
    """
    Compute L-R interaction score for all spots.

    I_s = x*_{s,ligand} · x*_{s,receptor}

    Parameters
    ----------
    adata    : AnnData
    ligand   : str — ligand gene name
    receptor : str — receptor gene name

    Returns
    -------
    scores : np.ndarray (S,) — per-spot L-R interaction scores
    """
    X = adata.layers.get("lognorm", adata.X)
    if issparse(X): X = X.toarray()

    genes = list(adata.var_names)
    if ligand not in genes or receptor not in genes:
        return np.zeros(adata.n_obs)

    l_idx = genes.index(ligand)
    r_idx = genes.index(receptor)
    return X[:, l_idx] * X[:, r_idx]


def compute_ccc_strength(adata, W_sparse, lr_pairs,
                          condition=""):
    """
    Compute spatiotemporal CCC strength:
        CCC_ij(t) = I_ij(t) × S_ij × h(dz_j/dt)

    Then aggregate to cell-type level using Θ matrix.

    Parameters
    ----------
    adata     : AnnData — with obsm['Theta'], obs['receptivity']
    W_sparse  : sparse matrix — spatial weight matrix
    lr_pairs  : list of (ligand, receptor) tuples
    condition : str — label for the condition

    Returns
    -------
    ccc_df : pd.DataFrame with columns:
        sender, receiver, ligand, receptor, lr_pair,
        strength, condition
    """
    Theta       = adata.obsm["Theta"]
    cell_types  = adata.uns["cell_types"]
    receptivity = adata.obs["receptivity"].values
    W           = W_sparse.toarray()

    X = adata.layers.get("lognorm", adata.X)
    if issparse(X): X = X.toarray()
    X = np.nan_to_num(X.astype(np.float32))
    genes = list(adata.var_names)

    records = []
    for (lig, rec) in lr_pairs:
        if lig not in genes or rec not in genes:
            continue

        l_idx = genes.index(lig)
        r_idx = genes.index(rec)
        l_expr = X[:, l_idx]              # Ligand expression (S,)
        r_expr = X[:, r_idx]              # Receptor expression (S,)

        # Spatially weighted receptor-receptivity signal
        r_weighted = r_expr * receptivity  # (S,)
        incoming   = W @ r_weighted        # (S,) — spatially weighted

        # Per-spot CCC: I_s × spatial_incoming
        spot_ccc = l_expr * incoming       # (S,)

        # Aggregate to cell-type level
        for i, ct_s in enumerate(cell_types):
            for j, ct_r in enumerate(cell_types):
                # CCC_ij = Σ_s Θ_{s,i} · spot_ccc_s · Θ_{s,j}
                strength = float(
                    (Theta[:, i] * spot_ccc * Theta[:, j]).sum()
                )
                if strength > 1e-8:
                    records.append({
                        "sender":    ct_s,
                        "receiver":  ct_r,
                        "ligand":    lig,
                        "receptor":  rec,
                        "lr_pair":   f"{lig}→{rec}",
                        "strength":  strength,
                        "condition": condition,
                    })

    ccc_df = pd.DataFrame(records).sort_values(
        "strength", ascending=False).reset_index(drop=True)
    return ccc_df


# ── Network construction ──────────────────────────────────────────────────

def build_ccc_network(ccc_df, threshold_pct=60):
    """
    Build directed weighted CCC network G(t) = (V, E(t)).

    Parameters
    ----------
    ccc_df        : pd.DataFrame — CCC interactions
    threshold_pct : int — percentile threshold for edge pruning

    Returns
    -------
    G : networkx.DiGraph — CCC network
    """
    if len(ccc_df) == 0:
        return nx.DiGraph()

    threshold = np.percentile(ccc_df["strength"], threshold_pct)
    G = nx.DiGraph()

    for _, row in ccc_df[ccc_df["strength"] >= threshold].iterrows():
        s  = row["sender"]
        r  = row["receiver"]
        w  = float(row["strength"])
        if G.has_edge(s, r):
            G[s][r]["weight"] += w
        else:
            G.add_edge(s, r, weight=w, lr_pair=row["lr_pair"])

    return G


# ── Rewiring analysis ─────────────────────────────────────────────────────

def rewiring_analysis(ccc_dev, ccc_aging, eps=1e-6):
    """
    Compute signaling rewiring between conditions.

    log2FC_ij = log2(str_aging + ε) - log2(str_dev + ε)

    Positive log2FC → gained in aging
    Negative log2FC → lost in aging

    Parameters
    ----------
    ccc_dev   : pd.DataFrame — developing CCC
    ccc_aging : pd.DataFrame — aging CCC
    eps       : float — small constant to avoid log(0)

    Returns
    -------
    rewiring : pd.DataFrame — with log2FC per interaction
    """
    # Merge on sender, receiver, lr_pair
    key = ["sender", "receiver", "lr_pair"]

    dev_agg   = ccc_dev.groupby(key)["strength"].sum().reset_index()
    aging_agg = ccc_aging.groupby(key)["strength"].sum().reset_index()

    dev_agg.columns   = key + ["str_dev"]
    aging_agg.columns = key + ["str_aging"]

    merged = pd.merge(dev_agg, aging_agg, on=key, how="outer").fillna(0)

    # Compute log2FC
    merged["log2FC"] = (
        np.log2(merged["str_aging"] + eps) -
        np.log2(merged["str_dev"]   + eps)
    )
    merged["delta"]  = merged["str_aging"] - merged["str_dev"]
    merged["status"] = merged["log2FC"].apply(
        lambda x: "Gained" if x > 1 else ("Lost" if x < -1 else "Stable")
    )

    rewiring = merged.sort_values(
        "log2FC", ascending=False).reset_index(drop=True)
    return rewiring


# ── L-R database loading ──────────────────────────────────────────────────

def load_lr_database(db_name="cellchatdb"):
    """
    Load L-R pairs from built-in database.

    Parameters
    ----------
    db_name : str — database name:
        'cellchatdb' — CellChatDB mouse (default)
        'nichenet'   — NicheNet
        'custom'     — user-provided list

    Returns
    -------
    lr_pairs : list of (ligand, receptor) tuples
    """
    # Built-in L-R pairs (subset used in paper)
    builtin_pairs = [
        ("Apoe",   "Ntrk2"),
        ("Spp1",   "Erbb4"),
        ("Tgfbr2", "Erbb4"),
        ("Flt1",   "Apoe"),
        ("Spp1",   "Flt1"),
        ("Apoe",   "Tgfbr2"),
        ("Erbb4",  "Ntrk2"),
        ("Spp1",   "Ntrk2"),
    ]

    # Try to load from liana package
    try:
        import liana
        resource = liana.resource.select_resource("consensus")
        pairs = [(row["ligand_complex"], row["receptor_complex"])
                 for _, row in resource.iterrows()]
        print(f"   Loaded {len(pairs)} L-R pairs from LIANA consensus")
        return pairs
    except Exception:
        pass

    print(f"   Using {len(builtin_pairs)} built-in L-R pairs")
    return builtin_pairs


# ── Results saving ────────────────────────────────────────────────────────

def save_results(output_dir, ccc_dev, ccc_aging,
                  rewiring, T_spatial):
    """
    Save all analysis results to output directory.

    Parameters
    ----------
    output_dir : str — output directory path
    ccc_dev    : pd.DataFrame — developing CCC
    ccc_aging  : pd.DataFrame — aging CCC
    rewiring   : pd.DataFrame — rewiring analysis
    T_spatial  : np.ndarray  — spatially constrained OT plan
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    ccc_dev.to_csv(
        f"{output_dir}/ccc_developing.csv", index=False)
    ccc_aging.to_csv(
        f"{output_dir}/ccc_aging.csv", index=False)
    rewiring.to_csv(
        f"{output_dir}/rewiring_results.csv", index=False)
    np.save(f"{output_dir}/ot_plan.npy", T_spatial)

    print(f"   Results saved to {output_dir}/")
    print(f"   ccc_developing.csv : {len(ccc_dev)} interactions")
    print(f"   ccc_aging.csv      : {len(ccc_aging)} interactions")
    print(f"   rewiring_results.csv: {len(rewiring)} pairs")
