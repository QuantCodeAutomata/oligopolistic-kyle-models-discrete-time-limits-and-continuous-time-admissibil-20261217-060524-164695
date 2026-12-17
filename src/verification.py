"""Monte-Carlo verification of the discrete-time equilibrium identities (experiments 1 and 2).

Public API
----------
run_discrete_mc(eq, regime, sigma_u, n_paths, batch, draw) -> dict[str, float | np.ndarray]
    ``draw(n, N)`` returns (v of shape (n,), du of shape (n, N)).
    Keys: n_paths, clearing_error, informed_mean, informed_se, mm_mean, mm_se, var_dvbar (N,), var_dw (N,),
    belief_end_var_mean (E[(v - vbar_N)^2]) and, for the baseline/observable regimes alike, vbar_N_mean.
verify_equilibrium(eq, regime, sigma_v, sigma_u, mc) -> dict[str, float]
    Scalar verification metrics comparing the Monte-Carlo output with theory.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.kyle_discrete import (direct_residuals, informed_profit_t0, market_maker_profit_t0,
                               second_order_conditions_hold)
from src.simulation import kalman_gain, market_clearing_error, profits, simulate_discrete


def run_discrete_mc(eq: dict, regime: str, sigma_u: float, n_paths: int, batch: int,
                    draw: Callable[[int, int], tuple[np.ndarray, np.ndarray]]) -> dict:
    """Simulate n_paths equilibrium paths in batches, keeping only running moments."""
    N = eq["N"]
    done = 0
    clearing = 0.0
    s_inf = ss_inf = s_mm = ss_mm = 0.0
    ss_dv = np.zeros(N)
    ss_dw = np.zeros(N)
    s_gap2 = 0.0
    while done < n_paths:
        n = min(batch, n_paths - done)
        v, du = draw(n, N)
        sim = simulate_discrete(eq, regime, v, du)
        clearing = max(clearing, market_clearing_error(sim, int(eq["M"])))
        pr = profits(sim, v)
        s_inf += pr["informed"].sum()
        ss_inf += (pr["informed"] ** 2).sum()
        s_mm += pr["market_maker"].sum()
        ss_mm += (pr["market_maker"] ** 2).sum()
        ss_dv += (sim["dvbar"] ** 2).sum(axis=0)
        ss_dw += (sim["dw"] ** 2).sum(axis=0)
        s_gap2 += ((v - sim["vbar"][:, -1]) ** 2).sum()
        done += n
    m_inf, m_mm = s_inf / n_paths, s_mm / n_paths
    se_inf = np.sqrt(max(ss_inf / n_paths - m_inf**2, 0.0) / n_paths)
    se_mm = np.sqrt(max(ss_mm / n_paths - m_mm**2, 0.0) / n_paths)
    return dict(n_paths=n_paths, clearing_error=clearing, informed_mean=m_inf, informed_se=se_inf,
                mm_mean=m_mm, mm_se=se_mm, var_dvbar=ss_dv / n_paths, var_dw=ss_dw / n_paths,
                terminal_gap_var=s_gap2 / n_paths)


def verify_equilibrium(eq: dict, regime: str, sigma_v: float, sigma_u: float, mc: dict) -> dict[str, float]:
    """Compare theory and Monte Carlo: residuals, second-order conditions, belief update, profits."""
    M, N, dt = eq["M"], eq["N"], eq["dt"]
    n_paths = mc["n_paths"]
    res = direct_residuals(eq, M, sigma_v, sigma_u, regime)
    q = eq["q"][1:]
    gain = kalman_gain(eq, sigma_u)[1:]
    sigma = eq["Sigma"]
    th_dv = sigma[:-1] - sigma[1:]
    z_dv = (mc["var_dvbar"] - th_dv) / (th_dv * np.sqrt(2.0 / n_paths))  # variance of a Gaussian: se = var sqrt(2/n)
    b = eq["beta"][1:] * dt
    th_dw = b**2 * sigma[:-1] + (1.0 - eq["rho"][1:]) ** 2 * sigma_u**2 * dt
    z_dw = (mc["var_dw"] - th_dw) / (th_dw * np.sqrt(2.0 / n_paths))
    th_inf = informed_profit_t0(eq, sigma_v, sigma_u)
    th_mm = market_maker_profit_t0(eq)
    return dict(
        N=N, M=M,
        direct_residual_max=max(res.values()),
        soc_hold=float(second_order_conditions_hold(eq, M)),
        q_in_range=float(np.all((q > 0) & (q <= (M - 2.0) / M * (1 + 1e-15)))),
        q_increasing_in_n=float(np.all(np.diff(q) > 0)),
        sigma_N=float(sigma[-1]), sigma_N_over_sigma_v2=float(sigma[-1] / sigma_v**2),
        kalman_gain_vs_psi_max_rel=float(np.max(np.abs(gain - eq["psi"][1:]) / eq["psi"][1:])),
        clearing_error_max=mc["clearing_error"],
        var_dvbar_max_abs_z=float(np.max(np.abs(z_dv))),
        var_dvbar_max_rel_err=float(np.max(np.abs(mc["var_dvbar"] / th_dv - 1.0))),
        var_dw_max_abs_z=float(np.max(np.abs(z_dw))),
        terminal_gap_var=mc["terminal_gap_var"],
        informed_theory=th_inf, informed_mc=mc["informed_mean"], informed_se=mc["informed_se"],
        informed_z=(mc["informed_mean"] - th_inf) / mc["informed_se"],
        mm_theory=th_mm, mm_mc=mc["mm_mean"], mm_se=mc["mm_se"],
        mm_z=(mc["mm_mean"] - th_mm) / mc["mm_se"],
    )
