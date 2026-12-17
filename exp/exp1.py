"""Experiment 1 / 2 driver: discrete-time equilibrium computation and simulation.

exp_1 (regime "baseline", Theorem 2.2): ``python -m exp.exp1``
exp_2 (regime "observable", Theorem 2.6): ``python -m exp.exp2``
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.generate_synthetic import draw_discrete_inputs, make_rng
from src import config
from src.kyle_discrete import solve_direct_system, solve_equilibrium
from src.reporting import parse_args, save_figure, save_table
from src.verification import run_discrete_mc, verify_equilibrium
import matplotlib.pyplot as plt


def run(regime: str, tag: str, full: bool) -> pd.DataFrame:
    """Solve, simulate and verify the equilibrium for every N of the grid; save table and figures."""
    M, sv, su = config.EXP12_M, config.SIGMA_V, config.SIGMA_U
    n_paths = config.EXP12_N_PATHS_PAPER if full else config.EXP12_N_PATHS_RUN
    rng = make_rng(config.SEED + (1 if regime == "baseline" else 2))
    rows = []
    for N in config.EXP12_N_GRID:
        eq = solve_equilibrium(N, M, sv, su, regime)
        mc = run_discrete_mc(eq, regime, su, n_paths, config.EXP12_BATCH,
                             lambda n, steps: draw_discrete_inputs(n, steps, sv, su, rng))
        row = verify_equilibrium(eq, regime, sv, su, mc)
        row["n_paths"] = n_paths
        if N == config.EXP12_DIRECT_ROOT_N:
            start = {"psi": eq["psi"] * (1.0 + 0.05 * np.cos(np.arange(N + 1)))}
            direct = solve_direct_system(N, M, sv, su, regime, start)
            row["direct_root_vs_q_psi_max_abs"] = float(np.max(np.abs(direct["psi"] - eq["psi"][1:])))
        else:
            row["direct_root_vs_q_psi_max_abs"] = np.nan
        rows.append(row)
        print(f"[{tag}] N={N}: informed z={row['informed_z']:.2f}, mm z={row['mm_z']:.2f}, "
              f"clearing={row['clearing_error_max']:.1e}, residual={row['direct_residual_max']:.1e}", flush=True)
    table = pd.DataFrame(rows)
    save_table(table, f"{tag}_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for N in config.EXP12_N_GRID:
        eq = solve_equilibrium(N, M, sv, su, regime)
        t = np.arange(1, N + 1) / N
        axes[0].plot(t, eq["q"][1:] * N, label=f"N={N}")
        axes[1].plot(t, eq["psi"][1:], label=f"N={N}")
        axes[2].plot(t, eq["rho"][1:], label=f"N={N}")
    for ax, ttl in zip(axes, ["N q_n", "psi_n", "rho_n"]):
        ax.set_xlabel("t_n = n/N")
        ax.set_title(f"{ttl} ({regime}, M={M})")
        ax.legend()
    save_figure(fig, f"{tag}_coefficients.png")
    return table


def main() -> None:
    args = parse_args("exp_1: baseline discrete-time equilibrium")
    run("baseline", "exp1", args.full)


if __name__ == "__main__":
    main()
