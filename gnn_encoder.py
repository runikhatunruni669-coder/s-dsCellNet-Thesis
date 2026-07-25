"""
gnn_encoder.py
==============
Graph Neural Network encoder for s-dsCellNet.

Architecture: 3-layer GCNConv
    Input (G genes) → 256 → 128 → K (latent_dim)

Core equation:
    H^(l+1)_s = ELU( Σ_{s'∈N(s)} (1/c_ss') W^(l) H^(l)_s' )
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import issparse

try:
    from torch_geometric.nn import GCNConv
    from torch_geometric.utils import from_scipy_sparse_matrix
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    print("Warning: torch_geometric not found. Using linear fallback.")


class GNNEncoder(nn.Module):
    """
    3-layer Graph Convolutional Network encoder.

    Parameters
    ----------
    input_dim  : int — number of input genes
    hidden_dim : int — hidden layer dimension (default: 256)
    latent_dim : int — output latent dimension (default: 32)
    """

    def __init__(self, input_dim, hidden_dim=256, latent_dim=32):
        super().__init__()

        if HAS_PYG:
            self.conv1 = GCNConv(input_dim,  hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim // 2)
            self.conv3 = GCNConv(hidden_dim // 2, latent_dim)
        else:
            # Fallback: simple linear encoder without graph
            self.conv1 = nn.Linear(input_dim,  hidden_dim)
            self.conv2 = nn.Linear(hidden_dim, hidden_dim // 2)
            self.conv3 = nn.Linear(hidden_dim // 2, latent_dim)

        # Decoder for reconstruction loss
        self.decoder = nn.Linear(latent_dim, input_dim)
        self.use_pyg  = HAS_PYG

    def encode(self, x, edge_index=None):
        """
        Encode input features to latent space.

        Parameters
        ----------
        x          : torch.Tensor (S, G) — normalized expression
        edge_index : torch.Tensor (2, E) — graph edges (if using GCN)

        Returns
        -------
        z : torch.Tensor (S, K) — latent cell state representations
        """
        if self.use_pyg and edge_index is not None:
            h = F.elu(self.conv1(x, edge_index))
            h = F.elu(self.conv2(h, edge_index))
            z = self.conv3(h, edge_index)
        else:
            h = F.elu(self.conv1(x))
            h = F.elu(self.conv2(h))
            z = self.conv3(h)
        return z

    def forward(self, x, edge_index=None):
        """Forward pass: encode then decode for reconstruction loss."""
        z    = self.encode(x, edge_index)
        x_rec= self.decoder(z)
        return z, x_rec


def train_gnn(adata, W_sparse, latent_dim=32, epochs=100,
              lr=1e-3, name=""):
    """
    Train the GNN encoder on spatial transcriptomics data.

    Parameters
    ----------
    adata      : AnnData — with normalized expression in .X or .layers
    W_sparse   : scipy.sparse — spatial weight matrix
    latent_dim : int — latent dimension (default: 32)
    epochs     : int — training epochs (default: 100)
    lr         : float — learning rate (default: 1e-3)
    name       : str — dataset name for progress display

    Returns
    -------
    adata : AnnData — with obsm['X_latent'] added
    """
    from scipy.sparse import issparse

    # Get expression data
    X = adata.layers.get("lognorm", adata.X)
    if issparse(X): X = X.toarray()
    X = np.nan_to_num(X.astype(np.float32))

    # Subset to HVGs if available
    if "highly_variable" in adata.var.columns:
        hvg_mask = adata.var["highly_variable"].values
        X_train  = X[:, hvg_mask]
    else:
        X_train = X

    S, G = X_train.shape
    X_tensor = torch.FloatTensor(X_train)

    # Build edge_index from sparse W
    edge_index = None
    if HAS_PYG:
        edge_index, _ = from_scipy_sparse_matrix(W_sparse)

    # Initialize model
    model   = GNNEncoder(G, latent_dim=latent_dim)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=1e-5)

    # Training loop
    model.train()
    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        z, x_rec = model(X_tensor, edge_index)
        loss = F.mse_loss(x_rec, X_tensor)
        loss.backward()
        optimizer.step()
        losses.append(float(loss))

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"   [{name}] Epoch {epoch+1:3d}/{epochs} "
                  f"| Loss: {losses[0]:.4f} → {losses[-1]:.4f}")

    # Extract latent representations
    model.eval()
    with torch.no_grad():
        z_all, _ = model(X_tensor, edge_index)
        Z = z_all.numpy()

    adata.obsm["X_latent"] = Z
    print(f"   [{name}] GNN done. Latent shape: {Z.shape}")
    return adata


def compute_receptivity(adata, W_sparse):
    """
    Compute cell receptivity h(dz_j/dt) from GNN latent states.

    Receptivity = normalized L2 norm of latent velocity:
        V_s = Σ_{s' ∈ N(s)} w_ss' · (z_s' - z_s)
        h_s = ||V_s||_2 / max(||V||_2)

    High receptivity → cell at a state transition boundary.

    Parameters
    ----------
    adata    : AnnData — with obsm['X_latent']
    W_sparse : scipy.sparse — spatial weight matrix

    Returns
    -------
    adata : AnnData — with obs['receptivity'] added
    """
    Z = adata.obsm["X_latent"]    # (S, K)
    W = W_sparse.toarray()         # (S, S)

    # Normalize rows of W
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    W_norm = W / row_sums

    # Latent velocity: V_s = Σ w_ss' (z_s' - z_s)
    Z_neighbor = W_norm @ Z            # (S, K) — weighted neighbor avg
    V = Z_neighbor - Z                 # (S, K) — displacement vectors

    # Receptivity = normalized L2 norm
    norms = np.linalg.norm(V, axis=1)  # (S,)
    max_norm = norms.max()
    if max_norm > 0:
        receptivity = norms / max_norm
    else:
        receptivity = norms

    adata.obs["receptivity"] = receptivity.astype(np.float32)

    print(f"   Receptivity: mean={receptivity.mean():.4f}, "
          f"max={receptivity.max():.4f}")
    return adata
