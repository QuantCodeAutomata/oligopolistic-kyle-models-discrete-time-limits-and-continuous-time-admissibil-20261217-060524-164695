"""Experiment 6: continuous-time finite-variation equilibrium (Theorem 4.2) and its comparison with the
unrestricted equilibrium (Table 1). ``python -m exp.exp6``"""
from __future__ import annotations

import numpy as np
import pandas as pd

from exp.exp5 import run, simulate_moments
from src import config
from src.continuous_time import equilibrium_parameters
from src.reporting import parse_args, save_table


def compare_regimes(full: bool) -> pd.DataFrame:
    """Profit shift between admissibility regimes (Section 6): the informed trader's profit difference equals
    one market maker's finite-variation profit and the noise traders' loss is identical."""
    M, sv, su = config.EXP56_M, config.SIGMA_V, config.SIGMA_U
    K = config.EXP56_K_PAPER if full else config.EXP56_K_RUN
    n = config.EXP56_N_PATHS_PAPER if full else config.EXP56_N_PATHS_RUN
    seed = config.SEED + 66
    fv = simulate_moments("baseline", K, n, seed)
    un = simulate_moments("observable", K, n, seed)
    pf, pu = equilibrium_parameters(M, sv, su, "baseline"), equilibrium_parameters(M, sv, su, "observable")
    se = lambda a, b: float(np.hypot(a, b))  # noqa: E731
    nt = lambda m: -(m["W_I"] + M * m["W_M"])  # noqa: E731
    rows = [
        ("informed profit, unrestricted minus finite-variation", un["W_I"] - fv["W_I"],
         se(un["W_I_se"], fv["W_I_se"]), pu["Pi_I"] - pf["Pi_I"]),
        ("reference: finite-variation market-maker profit sv su / (M (M-2))", fv["W_M"], fv["W_M_se"],
         sv * su / (M * (M - 2.0))),
        ("market-maker profit, finite-variation minus unrestricted", fv["W_M"] - un["W_M"],
         se(un["W_M_se"], fv["W_M_se"]), pf["Pi_M"] - pu["Pi_M"]),
        ("informed profit minus perfect-competition benchmark sv su, finite-variation", fv["W_I"] - sv * su,
         fv["W_I_se"], 0.0),
        ("informed profit minus perfect-competition benchmark sv su, unrestricted", un["W_I"] - sv * su,
         un["W_I_se"], pu["Pi_I"] - sv * su),
        ("noise-trader loss, finite-variation", nt(fv), se(fv["W_I_se"], M * fv["W_M_se"]), pf["Pi_N"]),
        ("noise-trader loss, unrestricted", nt(un), se(un["W_I_se"], M * un["W_M_se"]), pu["Pi_N"]),
        ("noise-trader loss, unrestricted minus finite-variation", nt(un) - nt(fv),
         se(se(un["W_I_se"], M * un["W_M_se"]), se(fv["W_I_se"], M * fv["W_M_se"])), 0.0),
    ]
    return pd.DataFrame([dict(quantity=q, monte_carlo=m, std_error=s, theory=t, difference=m - t,
                              z=(m - t) / s, K=K, n_paths=n) for q, m, s, t in rows])


def main() -> None:
    args = parse_args("exp_6: continuous-time finite-variation equilibrium")
    run("baseline", "exp6", args.full)
    comp = compare_regimes(args.full)
    save_table(comp, "exp6_regime_comparison.csv")
    print(comp.round(5).to_string())


if __name__ == "__main__":
    main()
