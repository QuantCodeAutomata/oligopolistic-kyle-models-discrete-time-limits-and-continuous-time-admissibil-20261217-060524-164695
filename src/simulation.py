"""Forward simulation of the discrete-time equilibria (Sections 2.1-2.2, Step 4 of the experiments).

Public API
----------
simulate_discrete(eq, regime, v, du) -> dict[str, np.ndarray]
    keys (n_paths x N unless noted): dx, du, dw, dvbar, dy (per market maker), p, vbar (n_paths x N+1)
profits(sim, v, M) -> dict[str, np.ndarray]
    per-path informed profit "informed" and market-maker profit "market_maker"
market_clearing_error(sim, M) -> float
"""
from __future__ import annotations

import numpy as np


def simulate_discrete(eq: dict, regime: str, v: np.ndarray, du: np.ndarray) -> dict[str, np.ndarray]:
    """Run the equilibrium forward for given terminal values v (n_paths,) and noise increments du (n_paths, N).

    Delta x_n = beta_n (v - vbar_{n-1}) dt - rho_n Delta u_n  (rho_n = 0 in the baseline, (2.4)/(2.19)),
    Delta w_n = Delta x_n + Delta u_n,  Delta vbar_n = psi_n Delta w_n  (2.7)/(2.21),
    p_n = vbar_{n-1} + (M-1)/(M-2) psi_n Delta w_n  (2.10),  Delta y^m_n = -Delta w_n / M  (2.11).
    """
    N, M, dt = eq["N"], eq["M"], eq["dt"]
    if du.shape != (len(v), N):
        raise ValueError("du must have shape (n_paths, N)")
    n_paths = len(v)
    beta, psi, rho = eq["beta"], eq["psi"], eq["rho"]
    dx = np.empty((n_paths, N))
    dw = np.empty((n_paths, N))
    dvbar = np.empty((n_paths, N))
    p = np.empty((n_paths, N))
    vbar = np.zeros((n_paths, N + 1))
    for n in range(1, N + 1):
        gap = v - vbar[:, n - 1]
        dxn = beta[n] * gap * dt
        if regime == "observable":
            dxn = dxn - rho[n] * du[:, n - 1]
        dwn = dxn + du[:, n - 1]
        dvn = psi[n] * dwn
        dx[:, n - 1] = dxn
        dw[:, n - 1] = dwn
        dvbar[:, n - 1] = dvn
        p[:, n - 1] = vbar[:, n - 1] + (M - 1.0) / (M - 2.0) * dvn
        vbar[:, n] = vbar[:, n - 1] + dvn
    return dict(dx=dx, du=du, dw=dw, dvbar=dvbar, dy=-dw / M, p=p, vbar=vbar)


def profits(sim: dict, v: np.ndarray) -> dict[str, np.ndarray]:
    """Per-path terminal profits: informed sum_n (v - p_n) dx_n and one market maker sum_n (v - p_n) dy_n."""
    gap = v[:, None] - sim["p"]
    return dict(informed=np.sum(gap * sim["dx"], axis=1), market_maker=np.sum(gap * sim["dy"], axis=1))


def market_clearing_error(sim: dict, M: int) -> float:
    """Max |sum_m dy^m_n + dx_n + du_n| over all paths and auctions (market clearing (2.1))."""
    total = M * sim["dy"] + sim["dx"] + sim["du"]
    return float(np.max(np.abs(total)))


def kalman_gain(eq: dict, sigma_u: float) -> np.ndarray:
    """Kalman-filter gain Cov(v - vbar_{n-1}, Delta w_n) / Var(Delta w_n), n = 1..N (index 0 is NaN).

    Delta w_n = beta_n dt (v - vbar_{n-1}) + (1 - rho_n) Delta u_n, so with Var(v - vbar_{n-1}) = Sigma_{n-1}
    the gain is beta_n dt Sigma_{n-1} / (beta_n^2 dt^2 Sigma_{n-1} + (1 - rho_n)^2 sigma_u^2 dt); the
    equilibrium requires it to equal psi_n (2.7)/(2.21).
    """
    dt, beta, rho, sigma = eq["dt"], eq["beta"], eq["rho"], eq["Sigma"]
    su2 = sigma_u**2
    out = np.full(eq["N"] + 1, np.nan)
    b = beta[1:] * dt
    var_w = b**2 * sigma[:-1] + (1.0 - rho[1:]) ** 2 * su2 * dt
    out[1:] = b * sigma[:-1] / var_w
    return out


def price_autocorrelation_theory(eq: dict) -> np.ndarray:
    """Exact Corr(Delta p_n, Delta p_{n+1}), n = 1..N-1 (eqs. (6.1)-(6.3)).

    Delta p_n = -(1/(M-2)) Delta vbar_{n-1} + ((M-1)/(M-2)) Delta vbar_n with Delta vbar_n uncorrelated and
    Var(Delta vbar_n) = Sigma_{n-1} - Sigma_n; Delta vbar_0 := 0 for n = 1 (p_0 = 0 = vbar_0).
    Returns an array of length N-1 whose entry k corresponds to n = k + 1.
    """
    M, sigma = eq["M"], eq["Sigma"]
    var_v = sigma[:-1] - sigma[1:]  # Var(Delta vbar_n), n = 1..N at positions 0..N-1
    a, b = 1.0 / (M - 2.0), (M - 1.0) / (M - 2.0)
    n = len(var_v)
    prev = np.concatenate(([0.0], var_v[:-1]))  # Var(Delta vbar_{n-1})
    var_dp = a**2 * prev + b**2 * var_v  # Var(Delta p_n)
    cov = -a * b * var_v[:-1]  # Cov(Delta p_n, Delta p_{n+1}) = -(1/(M-2)) ((M-1)/(M-2)) Var(Delta vbar_n)
    return cov[: n - 1] / np.sqrt(var_dp[:-1] * var_dp[1:])
