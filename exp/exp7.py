"""Experiment 7: process-level convergence and convergence of quadratic covariations (Theorems 5.1, 5.3).

``python -m exp.exp7``
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import draw_continuous_inputs, make_rng
from src import config
from src.continuous_time import belief_paths, equilibrium_parameters
from src.kyle_discrete import REGIMES, qhat_sequence, solve_equilibrium
from src.process_convergence import coupled_errors
from src.reporting import parse_args, save_figure, save_table


def run(full: bool) -> None:
    """Simulate paths on one fine grid, run every (regime, M, N) on the same paths and collect distances."""
    sv, su = config.SIGMA_V, config.SIGMA_U
    n_paths = config.EXP7_N_PATHS_PAPER if full else config.EXP7_N_PATHS_RUN
    K = config.EXP7_SUBSTEPS * max(config.EXP7_N_GRID)
    rng = make_rng(config.SEED + 7)
    eqs = {}
    for regime in REGIMES:
        for M in config.EXP7_M_LIST:
            qh = qhat_sequence(M, max(config.EXP7_N_GRID), regime)
            for N in config.EXP7_N_GRID:
                eqs[(regime, M, N)] = solve_equilibrium(N, M, sv, su, regime, qhat=qh)
    acc: dict[tuple, dict[str, list[np.ndarray]]] = {k: {} for k in eqs}
    done = 0
    while done < n_paths:
        n = min(config.EXP7_BATCH, n_paths - done)
        v, du, dI = draw_continuous_inputs(n, K, sv, su, rng)
        vbar = belief_paths(v, du, dI, sv, su)
        for key, eq in eqs.items():
            res = coupled_errors(eq, key[0], sv, su, v, du, vbar)
            for name, arr in res.items():
                acc[key].setdefault(name, []).append(arr)
        done += n
        print(f"[exp7] {done}/{n_paths} paths", flush=True)

    rows = []
    for (regime, M, N), d in acc.items():
        P = equilibrium_parameters(M, sv, su, regime)
        row = dict(regime=regime, M=M, N=N, n_paths=n_paths, fine_steps=K)
        for name, lst in d.items():
            a = np.concatenate(lst)
            row[name + "_mean"] = float(a.mean())
            row[name + "_q95"] = float(np.quantile(a, 0.95))
        for key, lim in (("XU", P["cov_xu"]), ("XW", P["cov_xw"]), ("XP", P["cov_xp"]), ("YYW", P["cov_yyw"])):
            row[f"end_{key}_limit"] = lim
        rows.append(row)
    table = pd.DataFrame(rows)
    save_table(table, "exp7_summary.csv")

    for regime in REGIMES:
        sub = table[(table.regime == regime) & (table.M == config.M_BASE)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for name in ("P", "X", "Vbar", "Y", "W", "U"):
            axes[0].loglog(sub.N, sub[name + "_mean"], marker="o", ms=3, label=name)
        axes[0].loglog(sub.N, sub.P_minus_Vbar_mean, "k--", marker="s", ms=3, label="P - Vbar")
        axes[0].set_xlabel("N")
        axes[0].set_ylabel("E sup_t |step process - limit|")
        axes[0].set_title(f"uniform distance to the limit ({regime}, M={config.M_BASE})")
        axes[0].legend(fontsize=7)
        for key in ("XU", "XW", "XP", "YYW"):
            axes[1].loglog(sub.N, sub["cov_" + key + "_mean"], marker="o", ms=3, label=f"[{key}]")
        axes[1].set_xlabel("N")
        axes[1].set_ylabel("E sup_n |[.]_{t_n} - limit * t_n|")
        axes[1].set_title(f"covariation error ({regime}, M={config.M_BASE})")
        axes[1].legend(fontsize=7)
        save_figure(fig, f"exp7_{regime}.png")


def main() -> None:
    args = parse_args("exp_7: process-level convergence and covariation limits")
    run(args.full)


if __name__ == "__main__":
    main()
