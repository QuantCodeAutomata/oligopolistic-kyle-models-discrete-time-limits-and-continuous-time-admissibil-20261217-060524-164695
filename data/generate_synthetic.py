"""Synthetic random inputs of the Kyle-model experiments (no market data is used).

All randomness of the replication is drawn here: the terminal asset value v_tilde ~ N(0, sigma_v^2),
independent of the noise-trader order flow, which is a Brownian motion with volatility sigma_u.
"""
from __future__ import annotations

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """Deterministic generator for a given integer seed."""
    return np.random.default_rng(seed)


def draw_discrete_inputs(n_paths: int, N: int, sigma_v: float, sigma_u: float,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw v_tilde ~ N(0, sigma_v^2) and i.i.d. noise increments Delta u_n ~ N(0, sigma_u^2 / N).

    Returns (v of shape (n_paths,), du of shape (n_paths, N)); Section 2 of the paper.
    """
    if n_paths < 1 or N < 1:
        raise ValueError("n_paths and N must be positive")
    v = sigma_v * rng.standard_normal(n_paths)
    du = sigma_u * np.sqrt(1.0 / N) * rng.standard_normal((n_paths, N))
    return v, du


def draw_continuous_inputs(n_paths: int, K: int, sigma_v: float, sigma_u: float,
                           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw v_tilde, the Brownian increments of u and the increments of I_t = int_0^t du_s / (1-s).

    The grid is t_k = k / K. For the first K-1 intervals the pair (Delta u_k, Delta I_k) is drawn
    from its exact bivariate Gaussian law, with
        Var(Delta u) = sigma_u^2 dt, Var(Delta I) = sigma_u^2 (1/(1-t_k) - 1/(1-t_{k-1})),
        Cov(Delta u, Delta I) = sigma_u^2 ln((1-t_{k-1}) / (1-t_k)).
    I is not integrable on the last interval, so only Delta u_K is drawn there (independently).

    Returns (v of shape (n_paths,), du of shape (n_paths, K), dI of shape (n_paths, K-1)).
    """
    if n_paths < 1 or K < 2:
        raise ValueError("n_paths must be positive and K at least 2")
    dt = 1.0 / K
    v = sigma_v * rng.standard_normal(n_paths)
    z1 = rng.standard_normal((n_paths, K))
    z2 = rng.standard_normal((n_paths, K - 1))
    du = sigma_u * np.sqrt(dt) * z1
    a = 1.0 - dt * np.arange(0, K - 1)  # 1 - t_{k-1}, k = 1..K-1
    r = dt / a
    ell = -np.log1p(-r)  # ln((1-t_{k-1}) / (1-t_k))
    cond_var = sigma_u**2 / dt * np.maximum(r**2 / (1.0 - r) - ell**2, 0.0)
    # regression of dI on du: (Cov / Var(du)) du = (ell / dt) * sigma_u sqrt(dt) z1
    dI = sigma_u * ell / np.sqrt(dt) * z1[:, :-1] + np.sqrt(cond_var) * z2
    return v, du, dI
