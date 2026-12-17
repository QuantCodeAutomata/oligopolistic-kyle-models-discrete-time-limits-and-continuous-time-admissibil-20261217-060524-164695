"""Experiments 3 / 4 driver: convergence rates of the discrete equilibrium coefficients as N -> infinity.

exp_3 (regime "baseline", Theorem 2.4): ``python -m exp.exp3``
exp_4 (regime "observable", Theorem 2.8): ``python -m exp.exp4``
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.convergence import coefficient_limits, loglog_slope, q_diagnostics, rate_factor, rate_groups, sup_errors
from src.kyle_discrete import qhat_sequence, solve_equilibrium
from src.reporting import parse_args, save_figure, save_table


def run(regime: str, tag: str) -> None:
    """Sup-norm errors of every coefficient on [0, c] over the grid N = 2^k, per M and per cutoff c."""
    sv, su = config.SIGMA_V, config.SIGMA_U
    Ns = [2**k for k in range(config.EXP34_K_MIN, config.EXP34_K_MAX + 1)]
    groups = rate_groups(regime)
    err_rows, slope_rows, qrows = [], [], []
    errs: dict[tuple[float, float, str], list[float]] = {}
    for M in config.EXP34_M_LIST:
        qh = qhat_sequence(M, max(Ns), regime)
        diag = q_diagnostics(qh, regime)
        qrows.append(dict(M=M, monotone_qhat_decreasing=bool(np.all(np.diff(qh) < 0)),
                          q_hat_in_range=bool(np.all((qh > 0) & (qh <= (M - 2.0) / M))), **diag))
        for c in config.EXP34_C_LIST:
            for N in Ns:
                eq = solve_equilibrium(N, M, sv, su, regime, qhat=qh)
                e = sup_errors(eq, qh, c, sv, su, regime)
                for g, names in groups.items():
                    for nm in names:
                        err_rows.append(dict(M=M, c=c, N=N, coefficient=nm, group=g, sup_error=e[nm],
                                             normalised=e[nm] * N / rate_factor(g, N)))
                        errs.setdefault((M, c, nm), []).append(e[nm])
            for g, names in groups.items():
                for nm in names:
                    e = np.array(errs[(M, c, nm)])
                    norm = e * np.array(Ns) / np.array([rate_factor(g, N) for N in Ns])
                    big = np.array(Ns) >= config.EXP34_RATE_N_MIN
                    slope = loglog_slope(Ns, e, g, config.EXP34_RATE_N_MIN)
                    slope_rows.append(dict(
                        M=M, c=c, coefficient=nm, group=g, slope=slope,
                        max_normalised=float(norm.max()), normalised_at_largest_N=float(norm[-1]),
                        normalised_max_over_large_N=float(norm[big].max()),
                        normalised_last_over_first_large=float(norm[-1] / norm[big][0])))
    save_table(pd.DataFrame(err_rows), f"{tag}_errors.csv")
    slopes = pd.DataFrame(slope_rows)
    save_table(slopes, f"{tag}_rates.csv")
    save_table(pd.DataFrame(qrows), f"{tag}_q_diagnostics.csv")
    for c in config.EXP34_C_LIST:
        print(slopes[slopes.c == c].groupby("group").slope.agg(["min", "max"]).to_string(), flush=True)

    errdf = pd.DataFrame(err_rows)
    save_table(_beta_blowup(regime, Ns), f"{tag}_beta_blowup.csv")
    M0, c0 = config.M_BASE, config.EXP34_C_LIST[0]
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4))
    for ax, (g, names) in zip(np.atleast_1d(axes), groups.items()):
        for nm in names:
            sub = errdf[(errdf.M == M0) & (errdf.c == c0) & (errdf.coefficient == nm)]
            ax.loglog(sub.N, sub.sup_error, marker="o", ms=3, label=nm)
        ax.loglog(Ns, [rate_factor(g, N) / N for N in Ns], "k--", label="rate")
        ax.set_xlabel("N")
        ax.set_ylabel(f"sup error on [0, {c0}]")
        ax.set_title(f"{g} (M={M0})")
        ax.legend(fontsize=7)
    save_figure(fig, f"{tag}_errors.png")

    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4))
    for ax, (g, names) in zip(np.atleast_1d(axes), groups.items()):
        for nm in names:
            sub = errdf[(errdf.M == M0) & (errdf.c == c0) & (errdf.coefficient == nm)]
            ax.semilogx(sub.N, sub.normalised, marker="o", ms=3, label=nm)
        ax.set_xlabel("N")
        ax.set_ylabel("N * error / rate numerator")
        ax.set_title(f"bounded? {g} (M={M0})")
        ax.legend(fontsize=7)
    save_figure(fig, f"{tag}_normalised.png")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for c in config.EXP34_C_LIST:
        sub = errdf[(errdf.M == M0) & (errdf.c == c) & (errdf.coefficient == "beta")]
        ax.loglog(sub.N, sub.sup_error, marker="o", ms=3, label=f"c={c}")
    ax.set_xlabel("N")
    ax.set_ylabel("sup |beta_N(t) - beta(t)|")
    ax.set_title(f"beta error versus cutoff c (M={M0})")
    ax.legend()
    save_figure(fig, f"{tag}_beta_cutoff.png")


def _beta_blowup(regime: str, Ns: list[int]) -> pd.DataFrame:
    """Error of beta at the last auction (t = (N-1)/N -> 1), where the uniform convergence of Theorem 2.4/2.8 fails."""
    M, sv, su = config.M_BASE, config.SIGMA_V, config.SIGMA_U
    qh = qhat_sequence(M, max(Ns), regime)
    lim = coefficient_limits(M, sv, su, regime)["beta"]
    rows = []
    for N in Ns:
        beta = solve_equilibrium(N, M, sv, su, regime, qhat=qh)["beta"]
        t_last = (N - 1) / N
        rows.append(dict(N=N, beta_last=beta[N], beta_limit_last=float(lim(t_last)),
                         abs_error=abs(beta[N] - float(lim(t_last))),
                         abs_error_over_N=abs(beta[N] - float(lim(t_last))) / N))
    return pd.DataFrame(rows)


def main() -> None:
    parse_args("exp_3: baseline coefficient convergence rates")
    run("baseline", "exp3")


if __name__ == "__main__":
    main()
