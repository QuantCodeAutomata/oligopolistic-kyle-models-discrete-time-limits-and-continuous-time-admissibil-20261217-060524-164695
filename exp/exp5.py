"""Experiments 5 / 6 driver: continuous-time equilibria simulated on a fine grid.

exp_5 (regime "observable", unrestricted admissibility, Theorem 3.3): ``python -m exp.exp5``
exp_6 (regime "baseline", finite-variation admissibility, Theorem 4.2): ``python -m exp.exp6``
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.generate_synthetic import draw_continuous_inputs, make_rng
from src import config
from src.continuous_time import (belief_paths, covariation, equilibrium_parameters, informed_strategy,
                                 wealth_informed, wealth_market_maker)
from src.reporting import parse_args, save_figure, save_table
import matplotlib.pyplot as plt


def simulate_moments(regime: str, K: int, n_paths: int, seed: int) -> dict[str, float]:
    """Monte-Carlo moments of the continuous-time equilibrium (Theorem 3.3 / 4.2) on a K-step grid.

    Returns means and standard errors of the objectives (3.4), (3.6), realised covariations over [0, 1]
    and the largest violations of v_bar = psi w_hat, market clearing and v_bar_1 = v_tilde.
    """
    M, sv, su = config.EXP56_M, config.SIGMA_V, config.SIGMA_U
    P = equilibrium_parameters(M, sv, su, regime)
    rng = make_rng(seed)
    acc: dict[str, list[np.ndarray]] = {k: [] for k in
                                        ("W_I", "W_M", "xu", "xw", "xx_adj", "xp", "yyw")}
    ident = clear = reveal = 0.0
    done = 0
    while done < n_paths:
        n = min(config.EXP56_BATCH, n_paths - done)
        v, du, dI = draw_continuous_inputs(n, K, sv, su, rng)
        vbar = belief_paths(v, du, dI, sv, su)
        s = informed_strategy(vbar, du, P["psi"])
        x, u, w = s["x"], s["u"], s["w"]
        y = -w / M
        acc["W_I"].append(wealth_informed(v, vbar, x, w, P["gamma_sigma"]))
        acc["W_M"].append(wealth_market_maker(v, vbar, y, w, P["gamma_minus_m"]))
        acc["xu"].append(covariation(x, u))
        acc["xw"].append(covariation(x, w))
        # [x, p] with p_t = vbar_t in the continuous-time limit (the price gap vanishes).
        acc["xp"].append(covariation(x, vbar) * (M - 1.0) / (M - 2.0))
        acc["yyw"].append(covariation(y, y + w))
        adj = x + P["rho"] * u  # x_hat + rho u has a vanishing continuous martingale part
        acc["xx_adj"].append(covariation(adj, adj))
        ident = max(ident, float(np.max(np.abs(vbar - P["psi"] * w))))
        clear = max(clear, float(np.max(np.abs(x + u + M * y))))
        reveal = max(reveal, float(np.max(np.abs(vbar[:, -1] - v))))
        done += n
    out: dict[str, float] = {}
    for k, lst in acc.items():
        a = np.concatenate(lst)
        out[k] = float(a.mean())
        out[k + "_se"] = float(a.std(ddof=1) / np.sqrt(len(a)))
    out.update(ident_err=ident, clearing_err=clear, reveal_err=reveal, K=K, n_paths=n_paths)
    return out


_PROFIT_ROWS = ("Pi_I", "Pi_M", "noise traders")  # unbiased Monte-Carlo means; covariations carry O(K^-1/2) grid bias


def table_rows(regime: str, mom: dict[str, float]) -> list[dict]:
    """One row per verified quantity: Monte-Carlo value, standard error, theoretical value."""
    P = equilibrium_parameters(config.EXP56_M, config.SIGMA_V, config.SIGMA_U, regime)
    ctr = P["cov_xp"]  # (M-1)/(M-2) psi * cov_xw is the covariation with the price (Theorem 5.3)
    rows = [
        ("Pi_I", mom["W_I"], mom["W_I_se"], P["Pi_I"]),
        ("Pi_M", mom["W_M"], mom["W_M_se"], P["Pi_M"]),
        ("[x,u]_1", mom["xu"], mom["xu_se"], P["cov_xu"]),
        ("[x,w]_1", mom["xw"], mom["xw_se"], P["cov_xw"]),
        ("[x,p]_1", mom["xp"], mom["xp_se"], ctr),
        ("[y,y+w]_1", mom["yyw"], mom["yyw_se"], P["cov_yyw"]),
        ("[x+rho u, x+rho u]_1", mom["xx_adj"], mom["xx_adj_se"], 0.0),
        ("noise traders", -(mom["W_I"] + config.EXP56_M * mom["W_M"]),
         float(np.hypot(mom["W_I_se"], config.EXP56_M * mom["W_M_se"])), P["Pi_N"]),
    ]
    return [dict(regime=regime, quantity=q, monte_carlo=m, std_error=se, theory=th, difference=m - th,
                 z=(m - th) / se if (se > 0 and q in _PROFIT_ROWS) else np.nan) for q, m, se, th in rows]


def run(regime: str, tag: str, full: bool) -> pd.DataFrame:
    """Main run at the configured grid and a discretisation-convergence check over grid sizes."""
    K = config.EXP56_K_PAPER if full else config.EXP56_K_RUN
    n_paths = config.EXP56_N_PATHS_PAPER if full else config.EXP56_N_PATHS_RUN
    seed = config.SEED + (5 if regime == "observable" else 6)
    mom = simulate_moments(regime, K, n_paths, seed)
    table = pd.DataFrame(table_rows(regime, mom))
    table["K"] = K
    table["n_paths"] = n_paths
    save_table(table, f"{tag}_summary.csv")
    checks = pd.DataFrame([dict(regime=regime, K=K, v_bar_minus_psi_w_max_abs=mom["ident_err"],
                                market_clearing_max_abs=mom["clearing_err"],
                                v_bar_1_minus_v_max_abs=mom["reveal_err"])])
    save_table(checks, f"{tag}_identities.csv")
    print(table.round(5).to_string(), flush=True)

    conv = []
    for Kc in config.EXP56_K_CONVERGENCE:
        m = simulate_moments(regime, Kc, config.EXP56_N_PATHS_RUN, seed + 100)
        P = equilibrium_parameters(config.EXP56_M, config.SIGMA_V, config.SIGMA_U, regime)
        conv.append(dict(regime=regime, K=Kc, Pi_I=m["W_I"], Pi_I_se=m["W_I_se"], Pi_I_theory=P["Pi_I"],
                         Pi_M=m["W_M"], Pi_M_se=m["W_M_se"], Pi_M_theory=P["Pi_M"],
                         cov_xu=m["xu"], cov_xu_theory=P["cov_xu"], cov_xw=m["xw"], cov_xw_theory=P["cov_xw"]))
    conv = pd.DataFrame(conv)
    save_table(conv, f"{tag}_grid_convergence.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (a, b, ttl) in zip(axes, [("Pi_I", "Pi_I_theory", "informed profit"),
                                      ("Pi_M", "Pi_M_theory", "market-maker profit")]):
        ax.errorbar(conv.K, conv[a], yerr=conv[a + "_se"], marker="o", label="Monte Carlo")
        ax.axhline(conv[b].iloc[0], color="k", ls="--", label="theory")
        ax.set_xscale("log")
        ax.set_xlabel("grid steps K")
        ax.set_ylabel(ttl)
        ax.set_title(f"{ttl} ({regime})")
        ax.legend()
    save_figure(fig, f"{tag}_profits.png")
    return table


def main() -> None:
    args = parse_args("exp_5: continuous-time unrestricted-admissibility equilibrium")
    run("observable", "exp5", args.full)


if __name__ == "__main__":
    main()
