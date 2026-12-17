"""Experiment 8: economic properties of the equilibria (Section 6, Table 1).

Part A: price-impact decomposition (6.1); Part B: expected profits and Table 1 limits;
Part C: price-change autocorrelation (6.2)-(6.3); Part D: speed of information revelation.

``python -m exp.exp8``
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import draw_discrete_inputs, make_rng
from src import config
from src.continuous_time import equilibrium_parameters
from src.kyle_discrete import (REGIMES, informed_profit_t0, market_maker_profit_t0, qhat_sequence,
                               solve_equilibrium)
from src.reporting import parse_args, save_figure, save_table
from src.simulation import price_autocorrelation_theory, profits, simulate_discrete


def _equilibria(regime: str, M: int) -> dict[int, dict]:
    """Equilibria for every N of the grid (one q-sequence is shared across N for a given M)."""
    qh = qhat_sequence(M, max(config.EXP8_N_GRID), regime)
    return {N: solve_equilibrium(N, M, config.SIGMA_V, config.SIGMA_U, regime, qhat=qh)
            for N in config.EXP8_N_GRID}


def _batches(N: int, n_paths: int, batch: int, rng: np.random.Generator):
    done = 0
    while done < n_paths:
        n = min(batch, n_paths - done)
        yield draw_discrete_inputs(n, N, config.SIGMA_V, config.SIGMA_U, rng)
        done += n


def part_a(full: bool) -> pd.DataFrame:
    """Price decomposition: p_n - vbar_n = psi_n dw_n / (M-2) and OLS of dp_n on (dvbar_{n-1}, dvbar_n)."""
    rng = make_rng(config.SEED + 81)
    N = config.EXP8_N_DECOMP
    rows = []
    for regime in REGIMES:
        for M in config.EXP8_M_LIST:
            eq = solve_equilibrium(N, M, config.SIGMA_V, config.SIGMA_U, regime)
            v, du = draw_discrete_inputs(config.EXP8_N_PATHS_DECOMP, N, config.SIGMA_V, config.SIGMA_U, rng)
            sim = simulate_discrete(eq, regime, v, du)
            psi = eq["psi"][1:]
            temp = sim["p"] - sim["vbar"][:, 1:]
            perm = sim["dvbar"]
            err_temp = np.max(np.abs(temp - psi * sim["dw"] / (M - 2.0)))
            err_perm = np.max(np.abs(sim["p"] - sim["vbar"][:, :-1] - (perm + temp)))
            dp = np.diff(np.concatenate([np.zeros((len(v), 1)), sim["p"]], axis=1), axis=1)[:, 1:]
            X = np.column_stack([perm[:, :-1].ravel(), perm[:, 1:].ravel()])
            coef, *_ = np.linalg.lstsq(X, dp.ravel(), rcond=None)
            rows.append(dict(regime=regime, M=M, N=N, n_paths=len(v),
                             max_err_temporary_impact=float(err_temp), max_err_price_split=float(err_perm),
                             ols_coef_lagged_dvbar=float(coef[0]), theory_coef_lagged=-1.0 / (M - 2.0),
                             ols_coef_current_dvbar=float(coef[1]), theory_coef_current=(M - 1.0) / (M - 2.0),
                             mean_temporary_over_permanent=float(np.mean(np.abs(temp).sum() / np.abs(perm).sum())),
                             theory_temporary_over_permanent=1.0 / (M - 2.0),
                             min_temporary_coefficient=float(np.min(psi) / (M - 2.0))))
    table = pd.DataFrame(rows)
    save_table(table, "exp8_price_impact.csv")
    return table


def part_b(full: bool) -> pd.DataFrame:
    """Value-function profits over the (regime, M, N) grid and Monte-Carlo profits for M = M_BASE."""
    sv, su = config.SIGMA_V, config.SIGMA_U
    rows = []
    for regime in REGIMES:
        for M in config.EXP8_M_LIST:
            P = equilibrium_parameters(M, sv, su, regime)
            for N, eq in _equilibria(regime, M).items():
                pi_i, pi_m = informed_profit_t0(eq, sv, su), market_maker_profit_t0(eq)
                rows.append(dict(regime=regime, M=M, N=N, informed_value=pi_i, market_maker_value=pi_m,
                                 noise_trader_value=-pi_i - M * pi_m,
                                 informed_limit=P["Pi_I"], market_maker_limit=P["Pi_M"],
                                 noise_trader_limit=P["Pi_N"], informed_perfect_competition=sv * su,
                                 informed_gap=pi_i - P["Pi_I"], market_maker_gap=pi_m - P["Pi_M"]))
    table = pd.DataFrame(rows)
    save_table(table, "exp8_profits_value_function.csv")

    rng = make_rng(config.SEED + 82)
    M = config.M_BASE
    mc_rows = []
    n_paths = config.EXP8_N_PATHS_PROFIT
    for regime in REGIMES:
        for N, eq in _equilibria(regime, M).items():
            s_i = ss_i = s_m = ss_m = 0.0
            for v, du in _batches(N, n_paths, config.EXP8_BATCH, rng):
                pr = profits(simulate_discrete(eq, regime, v, du), v)
                s_i += pr["informed"].sum()
                ss_i += (pr["informed"] ** 2).sum()
                s_m += pr["market_maker"].sum()
                ss_m += (pr["market_maker"] ** 2).sum()
            m_i, m_m = s_i / n_paths, s_m / n_paths
            se_i = np.sqrt((ss_i / n_paths - m_i**2) / n_paths)
            se_m = np.sqrt((ss_m / n_paths - m_m**2) / n_paths)
            pi_i, pi_m = informed_profit_t0(eq, sv, su), market_maker_profit_t0(eq)
            mc_rows.append(dict(regime=regime, M=M, N=N, n_paths=n_paths,
                                informed_mc=m_i, informed_se=se_i, informed_value=pi_i,
                                market_maker_mc=m_m, market_maker_se=se_m, market_maker_value=pi_m,
                                noise_trader_mc=-(m_i + M * m_m),
                                noise_trader_se=float(np.hypot(se_i, M * se_m))))
    mc = pd.DataFrame(mc_rows)
    save_table(mc, "exp8_profits_monte_carlo.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for regime, style in zip(REGIMES, ("-", "--")):
        sub = table[(table.regime == regime) & (table.M == M)]
        axes[0].semilogx(sub.N, sub.informed_value, style, marker="o", label=f"informed, {regime}")
        axes[0].axhline(sub.informed_limit.iloc[0], color="grey", ls=":", lw=1)
        axes[1].semilogx(sub.N, sub.market_maker_value, style, marker="o", label=f"market maker, {regime}")
        axes[1].axhline(sub.market_maker_limit.iloc[0], color="grey", ls=":", lw=1)
    axes[0].set_title(f"informed expected profit at t=0 (M={M}); dotted = Table 1 limits")
    axes[1].set_title(f"market-maker expected profit at t=0 (M={M})")
    for ax in axes:
        ax.set_xlabel("N")
        ax.set_ylabel("expected profit")
        ax.legend(fontsize=7)
    save_figure(fig, "exp8_profits.png")
    return table


def part_c(full: bool) -> pd.DataFrame:
    """Exact (6.2)-(6.3) and Monte-Carlo price-change autocorrelation; theoretical limit -(M-1)/((M-1)^2+1)."""
    sv, su = config.SIGMA_V, config.SIGMA_U
    rng = make_rng(config.SEED + 83)
    n_paths = config.EXP8_N_PATHS_PAPER if full else config.EXP8_N_PATHS_RUN
    rows = []
    for regime in REGIMES:
        for M in config.EXP8_M_LIST:
            limit = -(M - 1.0) / ((M - 1.0) ** 2 + 1.0)
            for N, eq in _equilibria(regime, M).items():
                th = price_autocorrelation_theory(eq)
                mid = th[N // 2 - 1]
                lo, hi = int(0.1 * N), int(0.9 * N)
                row = dict(regime=regime, M=M, N=N, limit=limit, theory_mid=mid,
                           theory_mean_10_90=float(th[lo:hi].mean()), theory_max=float(th.max()),
                           mc_mid=np.nan, mc_mid_se=np.nan, mc_mean_10_90=np.nan, n_paths=0)
                if M in config.EXP8_M_MC:
                    sxy = np.zeros(N)
                    sxx = np.zeros(N)
                    for v, du in _batches(N, n_paths, config.EXP8_BATCH, rng):
                        sim = simulate_discrete(eq, regime, v, du)
                        dp = np.diff(np.concatenate([np.zeros((len(v), 1)), sim["p"]], axis=1), axis=1)
                        sxx += (dp**2).sum(axis=0)
                        sxy[:-1] += (dp[:, :-1] * dp[:, 1:]).sum(axis=0)
                    corr = sxy[:-1] / np.sqrt(sxx[:-1] * sxx[1:])  # per-n sample correlation (means are zero)
                    k = N // 2 - 1
                    row.update(mc_mid=float(corr[k]), mc_mid_se=float((1 - corr[k] ** 2) / np.sqrt(n_paths)),
                               mc_mean_10_90=float(corr[lo:hi].mean()), n_paths=n_paths,
                               mc_max=float(corr.max()))
                rows.append(row)
    table = pd.DataFrame(rows)
    save_table(table, "exp8_autocorrelation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for M in config.EXP8_M_LIST:
        sub = table[(table.regime == "baseline") & (table.M == M)]
        axes[0].semilogx(sub.N, sub.theory_mid, marker="o", label=f"M={M}")
        axes[0].axhline(sub.limit.iloc[0], color="grey", ls=":", lw=1)
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("Corr(dp_n, dp_{n+1}) at n = N/2")
    axes[0].set_title("autocorrelation vs N (dotted: limit)")
    axes[0].legend()
    Ms = np.arange(3, 201)
    axes[1].plot(Ms, -(Ms - 1.0) / ((Ms - 1.0) ** 2 + 1.0))
    axes[1].set_xlabel("M")
    axes[1].set_ylabel("limit -(M-1)/((M-1)^2+1)")
    axes[1].set_title("limit autocorrelation vs M")
    save_figure(fig, "exp8_autocorrelation.png")
    return table


def part_d() -> pd.DataFrame:
    """Sigma_N(t) = sigma_v^2 (1 - t) identical across regimes and M (Part D)."""
    sv = config.SIGMA_V
    N = max(config.EXP8_N_GRID)
    rows = []
    sig = {}
    for regime in REGIMES:
        for M in config.EXP8_M_LIST:
            eq = solve_equilibrium(N, M, sv, config.SIGMA_U, regime)
            err = np.abs(eq["Sigma"] - sv**2 * (1.0 - np.arange(N + 1) / N))
            sig[(regime, M)] = eq["Sigma"]
            rows.append(dict(regime=regime, M=M, N=N, sup_err_vs_linear=float(err.max()),
                             sigma_at_half=float(eq["Sigma"][N // 2]), sigma_terminal=float(eq["Sigma"][N])))
    table = pd.DataFrame(rows)
    ref = sig[("baseline", config.EXP8_M_LIST[0])]
    table["sup_diff_vs_baseline_Mmin"] = [float(np.abs(sig[(r, m)] - ref).max()) for r, m in
                                          zip(table.regime, table.M)]
    save_table(table, "exp8_information_revelation.csv")
    return table


def main() -> None:
    args = parse_args("exp_8: economic properties of the equilibria")
    for name, fn in (("A", part_a), ("B", part_b), ("C", part_c)):
        print(f"[exp8] part {name}", flush=True)
        print(fn(args.full).round(5).head(12).to_string(), flush=True)
    print(part_d().round(6).to_string())


if __name__ == "__main__":
    main()
