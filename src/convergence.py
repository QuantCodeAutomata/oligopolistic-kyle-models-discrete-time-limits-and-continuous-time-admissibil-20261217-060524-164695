"""Convergence of the discrete-time equilibrium coefficients to their continuous-time limits (Theorems 2.4, 2.8).

Public API
----------
rate_groups(regime) -> dict[str, list[str]]            coefficient names by theoretical rate group
coefficient_limits(M, sigma_v, sigma_u, regime) -> dict[str, callable]   limit functions of t
sup_errors(eq, qhat, c, sigma_v, sigma_u, regime) -> dict[str, float]    sup_{t in [0, c]} |X_N(t) - X(t)|
rate_factor(group, N) -> float                           1, ln N or (ln N)^2 (numerators of the rates)
loglog_slope(N, err, group, n_min) -> float             slope b of log err = a + b log(rate expression)
q_diagnostics(qhat, regime) -> dict[str, float]          checks of (7.26)/(7.27) and (7.51)/(7.52) on q-hat

The step function is X_N(t) = X_{N, floor(Nt)} (2.18). psi, beta, gamma and rho are not defined at n = 0
(period index starts at 1), so for t < 1/N the value of period 1 is used.
"""
from __future__ import annotations

import numpy as np

GROUP_RATE1 = "rate_1_over_N"
GROUP_RATE_LOG = "rate_lnN_over_N"
GROUP_RATE_LOG2 = "rate_lnN2_over_N"


def rate_groups(regime: str) -> dict[str, list[str]]:
    """Coefficients by theoretical rate: Theorem 2.4 (baseline) and Theorem 2.8 (observable)."""
    if regime == "baseline":
        return {GROUP_RATE_LOG: ["Sigma", "psi", "alpha", "beta", "gamma"], GROUP_RATE_LOG2: ["delta", "nu"]}
    if regime == "observable":
        return {GROUP_RATE1: ["eta", "rho"],
                GROUP_RATE_LOG: ["Sigma", "psi", "alpha", "beta", "gamma", "xi"],
                GROUP_RATE_LOG2: ["delta", "nu"]}
    raise ValueError("regime must be 'baseline' or 'observable'")


def coefficient_limits(M: float, sigma_v: float, sigma_u: float, regime: str) -> dict:
    """Limit of each coefficient as a function of t: Theorem 2.4 (baseline), Theorem 2.8 (observable)."""
    sv, su = sigma_v, sigma_u
    if regime == "baseline":
        return {
            "Sigma": lambda t: sv**2 * (1.0 - t),
            "psi": lambda t: sv / su + 0.0 * t,
            "alpha": lambda t: su / (2.0 * sv) + 0.0 * t,
            "beta": lambda t: su / (sv * (1.0 - t)),
            "gamma": lambda t: (M - 2.0) * su / (M * (M - 1.0) * sv) + 0.0 * t,
            "delta": lambda t: sv * su / 2.0 * (1.0 - t),
            "nu": lambda t: sv * su / (M * (M - 2.0)) * (1.0 - t),
        }
    if regime == "observable":
        return {
            "eta": lambda t: -1.0 + 0.0 * t,
            "rho": lambda t: 1.0 / M + 0.0 * t,
            "Sigma": lambda t: sv**2 * (1.0 - t),
            "psi": lambda t: sv * M / (su * (M - 1.0)) + 0.0 * t,
            "alpha": lambda t: su * (M - 1.0) / (2.0 * sv * M) + 0.0 * t,
            "beta": lambda t: su * (M - 1.0) / (sv * M * (1.0 - t)),
            "gamma": lambda t: (M - 2.0) * su / (M**2 * sv) + 0.0 * t,
            "xi": lambda t: sv * (M - 1.0) / (2.0 * su * (M - 2.0)) + 0.0 * t,
            "delta": lambda t: sv * su * (M - 1.0) / (2.0 * (M - 2.0)) * (1.0 - t),
            "nu": lambda t: (M - 1.0) * sv * su / (M**2 * (M - 2.0)) * (1.0 - t),
        }
    raise ValueError("regime must be 'baseline' or 'observable'")


def _step_values(eq: dict, name: str, qhat: np.ndarray) -> np.ndarray:
    """Coefficient sequence indexed n = 0..N; eta + 1 and rho - 1/M are formed from q-hat via (7.53)."""
    N, M = eq["N"], eq["M"]
    if name == "eta":  # eta_n + 1 = (M-1)/(M-2) q-hat_{N-n-1}/(1+q-hat_{N-n-1}) for n <= N-1 (7.53)
        out = np.full(N + 1, np.nan)
        qq = qhat[:N]  # q-hat_0..q-hat_{N-1} correspond to n = N-1..0
        out[:N] = (M - 1.0) / (M - 2.0) * (qq / (1.0 + qq))[::-1]
        return out
    return np.asarray(eq[name])


def sup_errors(eq: dict, qhat: np.ndarray, c: float, sigma_v: float, sigma_u: float, regime: str) -> dict[str, float]:
    """Exact sup over t in [0, c] of |X_N(t) - X(t)| for every coefficient of the regime.

    X_N is piecewise constant and every limit is monotone in t, so the supremum over a cell
    [n/N, (n+1)/N) is approached at its endpoints; both endpoints (cut at c) of every cell
    meeting [0, c] are evaluated.
    """
    if not 0.0 < c < 1.0:
        raise ValueError("c must lie in (0, 1)")
    N, M = eq["N"], eq["M"]
    lim = coefficient_limits(M, sigma_v, sigma_u, regime)
    n_max = int(np.floor(N * c))
    n = np.arange(0, n_max + 1)
    t_left = n / N
    t_right = np.minimum((n + 1) / N, c)
    out: dict[str, float] = {}
    for name in sum(rate_groups(regime).values(), []):
        vals = _step_values(eq, name, qhat)
        idx = n if name in ("Sigma", "alpha", "delta", "nu", "eta", "xi") else np.maximum(n, 1)
        x = vals[idx]
        if name == "eta":  # x already holds eta + 1, whose limit is 0
            err = np.abs(x)
        else:
            err = np.maximum(np.abs(x - lim[name](t_left)), np.abs(x - lim[name](t_right)))
        out[name] = float(np.max(err))
    return out


def rate_factor(group: str, N: int) -> float:
    """Numerator of the rate bound C * factor / N: 1, ln N or (ln N)^2."""
    if group == GROUP_RATE1:
        return 1.0
    if group == GROUP_RATE_LOG:
        return float(np.log(N))
    if group == GROUP_RATE_LOG2:
        return float(np.log(N) ** 2)
    raise ValueError(group)


def loglog_slope(N: np.ndarray, err: np.ndarray, group: str, n_min: int = 1) -> float:
    """Slope b of log err = a + b log(rate_factor(N) / N), fitted over N >= n_min (expected value 1)."""
    N = np.asarray(N, dtype=float)
    err = np.asarray(err, dtype=float)
    keep = (N >= n_min) & (err > 0)
    if keep.sum() < 2:
        raise ValueError("not enough points for the regression")
    x = np.log(np.array([rate_factor(group, int(n)) for n in N[keep]]) / N[keep])
    return float(np.polyfit(x, np.log(err[keep]), 1)[0])


def q_diagnostics(qhat: np.ndarray, regime: str) -> dict[str, float]:
    """Diagnostics on q-hat_n, n >= 1.

    max_normalised: max_n |n q-hat_n - 1| / (ln(n) / n) over n >= 2 (bounded by C, (7.27) / (7.52)).
    bounds_hold: baseline 1/(n+4+ln n) < q-hat_n < 1/(n+1) (7.26);
                 observable 1/(n+3) < q-hat_n < 1/(n+1-2 ln(n+1)) (7.51), the upper bound applying where its
                 denominator is positive.
    """
    n = np.arange(1, len(qhat))
    q = qhat[1:]
    nn = n[1:].astype(float)
    ratio = np.abs(nn * q[1:] - 1.0) / (np.log(nn) / nn)
    if regime == "baseline":
        ok = np.all(q > 1.0 / (n + 4.0 + np.log(n))) and np.all(q < 1.0 / (n + 1.0))
    else:
        den = n + 1.0 - 2.0 * np.log(n + 1.0)
        pos = den > 0
        ok = np.all(q > 1.0 / (n + 3.0)) and np.all(q[pos] < 1.0 / den[pos])
    return dict(max_normalised=float(np.max(ratio)), last_normalised=float(ratio[-1]), bounds_hold=bool(ok))
