"""
sde_model.py
============
Stochastic Differential Equation model for s-dsCellNet.

Core SDE:
    dz(t) = F_θ(z, t) dt  +  √(2D) dW(t)

Solved via Euler-Maruyama:
    z(t+Δt) = z(t) + F_θ(z,t)·Δt + √(2D·Δt)·ε,   ε ~ N(0, I_K)
"""

import numpy as np
import torch
import torch.nn as nn


class DriftNetwork(nn.Module):
    """
    Neural drift function F_θ(z, t).

    A 3-layer MLP with Tanh activations that maps
    (z, t) → dz/dt (deterministic drift direction).

    Parameters
    ----------
    latent_dim  : int — dimension of latent space
    hidden_dim  : int — hidden layer size (default: 64)
    """

    def __init__(self, latent_dim, hidden_dim=64):
        super().__init__()
        # +1 for time input t
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z, t):
        """
        Compute drift at state z and time t.

        Parameters
        ----------
        z : torch.Tensor (S, K) — current cell states
        t : float — current time

        Returns
        -------
        dz : torch.Tensor (S, K) — drift direction
        """
        S = z.shape[0]
        t_vec = torch.full((S, 1), t, dtype=z.dtype)
        zt    = torch.cat([z, t_vec], dim=1)
        return self.net(zt)


class SDEModel:
    """
    Stochastic Differential Equation model for cell state dynamics.

    Parameters
    ----------
    latent_dim : int — latent space dimension (default: 32)
    hidden_dim : int — drift network hidden size (default: 64)
    diffusion  : float — diffusion coefficient D (default: 0.05)
    """

    def __init__(self, latent_dim=32, hidden_dim=64, diffusion=0.05):
        self.latent_dim = latent_dim
        self.diffusion  = diffusion
        self.drift_net  = DriftNetwork(latent_dim, hidden_dim)

    def step(self, z, t, dt):
        """
        Euler-Maruyama step:
            z(t+dt) = z(t) + F_θ(z,t)·dt + √(2D·dt)·ε

        Parameters
        ----------
        z  : np.ndarray (S, K) — current cell states
        t  : float — current time
        dt : float — time step size

        Returns
        -------
        z_new : np.ndarray (S, K) — updated cell states
        """
        z_tensor = torch.FloatTensor(z)

        with torch.no_grad():
            drift = self.drift_net(z_tensor, t).numpy()

        noise_scale = np.sqrt(2 * self.diffusion * dt)
        noise       = np.random.randn(*z.shape) * noise_scale

        z_new = z + drift * dt + noise
        return z_new


def simulate_trajectories(sde_model, Z0, t_steps=[0.0, 0.5, 1.0]):
    """
    Simulate SDE trajectories from initial state Z0.

    Models cell state evolution from developing (t=0) through
    transitional (t=0.5) to aging (t=1.0) conditions.

    Parameters
    ----------
    sde_model : SDEModel — initialized SDE model
    Z0        : np.ndarray (S, K) — initial cell states (developing)
    t_steps   : list of float — time points to record

    Returns
    -------
    trajectories : list of np.ndarray — cell states at each time point

    Example
    -------
    >>> sde = SDEModel(latent_dim=32)
    >>> traj = simulate_trajectories(sde, Z_developing, [0, 0.5, 1.0])
    >>> print(f"t=0  variance: {traj[0].var():.4f}")
    >>> print(f"t=1  variance: {traj[-1].var():.4f}")
    """
    Z = Z0.copy().astype(np.float32)
    trajectories = []
    t_sorted = sorted(t_steps)

    current_t = t_sorted[0]
    if current_t == 0.0:
        trajectories.append(Z.copy())

    dt = 0.01  # Small step size for numerical stability

    for t_target in t_sorted[1:]:
        while current_t < t_target - 1e-8:
            step = min(dt, t_target - current_t)
            Z    = sde_model.step(Z, current_t, step)
            current_t += step
        trajectories.append(Z.copy())

    print(f"   SDE trajectories: {len(trajectories)} time points")
    for i, (t, traj) in enumerate(zip(t_sorted, trajectories)):
        print(f"   t={t:.1f}: variance={traj.var():.4f}")

    return trajectories


def compute_trajectory_variance(trajectories):
    """
    Compute variance at each trajectory time point.

    Increasing variance → transcriptomic diversification during aging.

    Parameters
    ----------
    trajectories : list of np.ndarray

    Returns
    -------
    variances : list of float — variance at each time point
    """
    return [float(traj.var()) for traj in trajectories]
