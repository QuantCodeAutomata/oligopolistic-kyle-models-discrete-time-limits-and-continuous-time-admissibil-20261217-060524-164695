"""Continuous-time equilibria on a fine grid (Theorems 3.3 and 4.2) and their wealth objectives.

``regime`` follows the discrete-time naming: "observable" is the unrestricted-admissibility
equilibrium of Theorem 3.3 (rho = 1/M) and "baseline" is the finite-variation equilibrium of
Theorem 4.2 (rho = 0). Both have the belief process
    d vbar_t = (v - vbar_t)/(1-t) dt + (sigma_v/sigma_u) du_t,   vbar_t = v t + (sigma_v/sigma_u)(1-t) I_t,
with I_t = int_0^t du_s/(1-s) (7.61), driven by the same noise path u that drives the order flow, and
x_hat = vbar/psi - u (3.16).

Public API
----------
equilibrium_parameters(M, sigma_v, sigma_u, regime) -> dict
belief_paths(v, du, dI, sigma_v, sigma_u) -> np.ndarray  (n_paths x K+1)
informed_strategy(vbar, du, psi) -> dict[str, np.ndarray]  keys: u, x, w (n_paths x K+1)
wealth_informed(v, vbar, x, w, gamma_sigma) -> np.ndarray  per-path objective (3.4) on the grid
wealth_market_maker(v, vbar, y, w, gamma_minus_m) -> np.ndarray  per-path objective (3.6) on the grid
covariation(a, b, upto=None) -> np.ndarray  realised sum of Delta a * Delta b
"""
from __future__ import annotations

import numpy as np


def equilibrium_parameters(M: float, sigma_v: float, sigma_u: float, regime: str) -> dict[str, float]:
    """Equilibrium coefficients, expected profits (Table 1) and covariation limits (Theorem 5.3).

    Keys: psi, rho, gamma_m, gamma_sigma, gamma_minus_m, Pi_I, Pi_M, Pi_N, cov_xu, cov_xw, cov_xp, cov_yyw
    (the covariation entries are the per-unit-time limits).
    """
    if M < 3 or sigma_v <= 0 or sigma_u <= 0:
        raise ValueError("require M >= 3, sigma_v > 0, sigma_u > 0")
    sv, su = sigma_v, sigma_u
    if regime == "observable":
        psi = M * sv / ((M - 1.0) * su)
        rho = 1.0 / M
        pi_i = (M - 1.0) ** 2 / (M * (M - 2.0)) * sv * su
        pi_m = (M - 1.0) / (M**2 * (M - 2.0)) * sv * su
    elif regime == "baseline":
        psi = sv / su
        rho = 0.0
        pi_i = sv * su
        pi_m = sv * su / (M * (M - 2.0))
    else:
        raise ValueError("regime must be 'baseline' or 'observable'")
    gamma_m = (M - 2.0) / (M * (M - 1.0) * psi)  # (3.18)
    gamma_sigma = M * gamma_m
    return dict(
        psi=psi, rho=rho, gamma_m=gamma_m, gamma_sigma=gamma_sigma, gamma_minus_m=(M - 1.0) * gamma_m,
        Pi_I=pi_i, Pi_M=pi_m, Pi_N=-pi_i - M * pi_m,
        cov_xu=-rho * su**2,
        cov_xw=-rho * (1.0 - rho) * su**2,
        cov_xp=-(M - 1.0) / (M - 2.0) * psi * rho * (1.0 - rho) * su**2,
        cov_yyw=-(M - 1.0) / M**2 * (1.0 - rho) ** 2 * su**2,
    )


def belief_paths(v: np.ndarray, du: np.ndarray, dI: np.ndarray, sigma_v: float, sigma_u: float) -> np.ndarray:
    """Belief process vbar on the grid t_j = j/K, j = 0..K, from the exactly sampled (du, dI), (7.61).

    vbar_j = v t_j + (sigma_v/sigma_u)(1 - t_j) I_j for j < K and vbar_K = v (full revelation,
    the limit of (1-t) I_t as t -> 1 is 0).
    """
    n_paths, K = du.shape
    if dI.shape != (n_paths, K - 1):
        raise ValueError("dI must have shape (n_paths, K-1)")
    t = np.arange(K + 1) / K
    vbar = np.empty((n_paths, K + 1))
    I = np.zeros((n_paths, K))
    np.cumsum(dI, axis=1, out=I[:, 1:])
    vbar[:, :K] = v[:, None] * t[:K] + (sigma_v / sigma_u) * (1.0 - t[:K]) * I
    vbar[:, K] = v
    return vbar


def informed_strategy(vbar: np.ndarray, du: np.ndarray, psi: float) -> dict[str, np.ndarray]:
    """Cumulative noise u, informed strategy x_hat = vbar/psi - u (3.16) and order flow w_hat = x_hat + u."""
    u = np.zeros_like(vbar)
    np.cumsum(du, axis=1, out=u[:, 1:])
    x = vbar / psi - u
    return dict(u=u, x=x, w=x + u)


def _left_integral(v: np.ndarray, vbar: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Left-point sum_k (v - vbar_{k-1}) (z_k - z_{k-1}), the discretised int (v - vbar_{t-}) dz."""
    return np.sum((v[:, None] - vbar[:, :-1]) * np.diff(z, axis=1), axis=1)


def wealth_informed(v: np.ndarray, vbar: np.ndarray, x: np.ndarray, w: np.ndarray, gamma_sigma: float) -> np.ndarray:
    """Informed trader's objective (3.4): int (v - vbar_{t-}) dx - (1/gamma_Sigma) d[x, w]."""
    return _left_integral(v, vbar, x) - np.sum(np.diff(x, axis=1) * np.diff(w, axis=1), axis=1) / gamma_sigma


def wealth_market_maker(v: np.ndarray, vbar: np.ndarray, y: np.ndarray, w: np.ndarray,
                        gamma_minus_m: float) -> np.ndarray:
    """Market maker's objective (3.6): int (v - vbar_{t-}) dy - (1/gamma^{-m}) d[y, y + w]."""
    dy, dw = np.diff(y, axis=1), np.diff(w, axis=1)
    return _left_integral(v, vbar, y) - np.sum(dy * (dy + dw), axis=1) / gamma_minus_m


def covariation(a: np.ndarray, b: np.ndarray, upto: int | None = None) -> np.ndarray:
    """Realised covariation sum_{k<=upto} Delta a_k Delta b_k per path (upto = number of grid steps)."""
    da, db = np.diff(a, axis=1), np.diff(b, axis=1)
    if upto is not None:
        da, db = da[:, :upto], db[:, :upto]
    return np.sum(da * db, axis=1)
