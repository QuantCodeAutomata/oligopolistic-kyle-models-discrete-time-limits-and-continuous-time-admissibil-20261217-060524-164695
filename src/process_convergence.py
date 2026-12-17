"""Process-level convergence of the discrete equilibria to the continuous-time ones (Theorems 5.1 and 5.3).

The discrete noise increments are the coarsened increments of one fine Brownian path u, and the
continuous-time equilibrium is built from the same fine path (representation (7.61)), so that both live on
one probability space.

Public API
----------
coupled_errors(eq, regime, sigma_v, sigma_u, v, du_fine, vbar_fine) -> dict[str, np.ndarray]
    per-path uniform distances between the cadlag step processes and the continuous limits (keys
    P, X, Vbar, Y, W, U, P_minus_Vbar, W_minus_Vbar_over_psi), per-path covariation errors
    sup_n |[.]_{t_n} - limit * t_n| (keys cov_XU, cov_XW, cov_XP, cov_YYW), terminal covariations
    (keys end_XU, end_XW, end_XP, end_YYW) and max_abs_dvbar.
"""
from __future__ import annotations

import numpy as np

from src.continuous_time import equilibrium_parameters
from src.simulation import simulate_discrete


def _step_on_fine_grid(levels: np.ndarray, sub: int) -> np.ndarray:
    """Cadlag step process Z_t = z_{floor(N t)} on the fine grid t_j = j / (N sub), j = 0..N sub.

    ``levels`` holds z_0..z_N (n_paths x N+1); the last fine point t = 1 takes z_N.
    """
    return np.concatenate([np.repeat(levels[:, :-1], sub, axis=1), levels[:, -1:]], axis=1)


def _levels(increments: np.ndarray) -> np.ndarray:
    """Cumulative levels with a leading zero."""
    out = np.zeros((increments.shape[0], increments.shape[1] + 1))
    np.cumsum(increments, axis=1, out=out[:, 1:])
    return out


def _running_cov_error(da: np.ndarray, db: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """sup over auctions n of |sum_{k<=n} da_k db_k - rate * n / N| and the terminal covariation per path."""
    N = da.shape[1]
    run = np.cumsum(da * db, axis=1)
    target = rate * np.arange(1, N + 1) / N
    return np.max(np.abs(run - target), axis=1), run[:, -1]


def coupled_errors(eq: dict, regime: str, sigma_v: float, sigma_u: float, v: np.ndarray,
                   du_fine: np.ndarray, vbar_fine: np.ndarray) -> dict[str, np.ndarray]:
    """Run the discrete equilibrium on the coarsened noise and compare with the limit built on the fine path."""
    N, M = eq["N"], eq["M"]
    K = du_fine.shape[1]
    if K % N:
        raise ValueError("the fine grid must be a multiple of N")
    sub = K // N
    n = len(v)
    du = du_fine.reshape(n, N, sub).sum(axis=2)
    sim = simulate_discrete(eq, regime, v, du)
    P = equilibrium_parameters(M, sigma_v, sigma_u, regime)
    psi = P["psi"]

    u_fine = _levels(du_fine)
    w_lim = vbar_fine / psi
    x_lim = w_lim - u_fine
    y_lim = -w_lim / M
    levels = dict(
        X=_levels(sim["dx"]), U=_levels(du), W=_levels(sim["dw"]), Vbar=sim["vbar"],
        Y=_levels(sim["dy"]), P=np.concatenate([np.zeros((n, 1)), sim["p"]], axis=1))
    limits = dict(X=x_lim, U=u_fine, W=w_lim, Vbar=vbar_fine, Y=y_lim, P=vbar_fine)
    out: dict[str, np.ndarray] = {}
    for name, lev in levels.items():
        out[name] = np.max(np.abs(_step_on_fine_grid(lev, sub) - limits[name]), axis=1)
    out["P_minus_Vbar"] = np.max(np.abs(levels["P"] - levels["Vbar"]), axis=1)
    out["W_minus_Vbar_over_psi"] = np.max(np.abs(levels["W"] - levels["Vbar"] / psi), axis=1)

    dp = np.diff(levels["P"], axis=1)
    for key, (da, db, rate) in dict(
        XU=(sim["dx"], du, P["cov_xu"]), XW=(sim["dx"], sim["dw"], P["cov_xw"]),
        XP=(sim["dx"], dp, P["cov_xp"]), YYW=(sim["dy"], sim["dy"] + sim["dw"], P["cov_yyw"]),
    ).items():
        out["cov_" + key], out["end_" + key] = _running_cov_error(da, db, rate)
    out["max_abs_dvbar"] = np.max(np.abs(sim["dvbar"]), axis=1)
    return out
