"""Discrete-time oligopolistic Kyle equilibria (Theorems 2.2 and 2.6).

Public API
----------
qhat_sequence(M, n_max, regime) -> np.ndarray            q-hat_0..q-hat_{n_max}, q-hat_0=(M-2)/M
solve_equilibrium(N, M, sigma_v, sigma_u, regime, qhat=None) -> dict[str, np.ndarray]
direct_residuals(eq, M, sigma_v, sigma_u, regime) -> dict[str, float]
second_order_conditions_hold(eq, M) -> bool
solve_direct_system(N, M, sigma_v, sigma_u, regime, start) -> dict[str, np.ndarray]
informed_profit_t0(eq, sigma_v, sigma_u) -> float
market_maker_profit_t0(eq) -> float

``regime`` is "baseline" (informed trader does not observe noise, Theorem 2.2) or
"observable" (informed trader observes the contemporaneous noise, Theorem 2.6).

Index convention: every returned array has length N+1 and is indexed by the period
n = 0..N. Coefficients that exist only for n = 1..N (q, psi, beta, gamma, rho) hold NaN
at n = 0.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, root

REGIMES = ("baseline", "observable")
_EPS_R = 4.0 * np.finfo(float).eps  # smallest relative tolerance accepted by brentq


def _check_inputs(M: float, sigma_v: float, sigma_u: float, regime: str) -> None:
    if M < 3:
        raise ValueError("M must be at least 3")
    if sigma_v <= 0 or sigma_u <= 0:
        raise ValueError("sigma_v and sigma_u must be positive")
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}")


def _f_g(M: float, regime: str):
    """Functions f, g of the q-recursion f(q_hat_{n-1}) = g(q_hat_n).

    baseline: (7.19); observable: (7.44).
    """
    a = 2.0 / (M - 2.0)
    b = M / (M - 2.0)
    if regime == "baseline":
        def f(x: float) -> float:
            return x / (1.0 - a * x) ** 2

        def g(x: float) -> float:
            return x / ((1.0 + x) * (1.0 - b * x) ** 2)
    else:
        def f(x: float) -> float:
            return x * (1.0 + x) ** 2 / (1.0 - a * x) ** 2

        def g(x: float) -> float:
            return x * (1.0 + x) / (1.0 - b * x) ** 2
    return f, g


def _bracket(q_prev: float, regime: str) -> tuple[float, float]:
    """Bracket of q_hat_n given q_hat_{n-1} implied by the paper's two-sided bounds (7.24), (7.49)."""
    lo = q_prev / (1.0 + 2.0 * q_prev)
    if regime == "baseline":
        hi = q_prev / (1.0 + q_prev)
    else:
        hi = 2.0 * q_prev / (2.0 + q_prev)  # the sharper bound q/(1+q-q^2) is unresolved in float64 for large n
    return lo, hi


@lru_cache(maxsize=64)
def _qhat_cached(M: float, n_max: int, regime: str) -> np.ndarray:
    f, g = _f_g(M, regime)
    qhat = np.empty(n_max + 1)
    qhat[0] = (M - 2.0) / M
    for n in range(1, n_max + 1):
        target = f(qhat[n - 1])
        lo, hi = _bracket(qhat[n - 1], regime)
        qhat[n] = brentq(lambda x: g(x) - target, lo, hi, xtol=1e-300, rtol=_EPS_R, maxiter=500)
    qhat.setflags(write=False)
    return qhat


def qhat_sequence(M: float, n_max: int, regime: str) -> np.ndarray:
    """Sequence q_hat_0..q_hat_{n_max} with f(q_hat_{n-1}) = g(q_hat_n), q_hat_0 = (M-2)/M.

    q_n = q_hat_{N-n} for a model with N periods (proof of Theorems 2.4 / 2.8). The sequence does
    not depend on N, so one call serves every N <= n_max. Each step is a scalar root solve of the
    strictly increasing g (scipy.optimize.brentq); the returned array is read-only.
    """
    _check_inputs(M, 1.0, 1.0, regime)
    if n_max < 1:
        raise ValueError("n_max must be at least 1")
    return _qhat_cached(float(M), int(n_max), regime)


def _tail_sums(increments: np.ndarray) -> np.ndarray:
    """out[n] = sum_{k=n+1}^{N} increments[k] for n = 0..N (increments[0] is ignored)."""
    out = np.zeros_like(increments)
    out[:-1] = np.cumsum(increments[:0:-1])[::-1]
    return out


def solve_equilibrium(N: int, M: float, sigma_v: float, sigma_u: float, regime: str,
                      qhat: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Unique symmetric linear equilibrium of the N-period model via the q-construction.

    Baseline: (7.15)-(7.23) with Theorem 2.2 recursions. Observable: (7.40)-(7.48), (2.24)-(2.28).
    Returns keys: q, Sigma, psi, alpha, beta, gamma, delta, nu (all regimes) and rho, eta, xi
    (observable only; rho = 0 in the baseline), plus scalars dt, N, M.
    """
    _check_inputs(M, sigma_v, sigma_u, regime)
    if N < 2:
        raise ValueError("N must be at least 2")
    dt = 1.0 / N
    qh = qhat_sequence(M, N, regime) if qhat is None else qhat
    if len(qh) < N + 1:
        raise ValueError("qhat is shorter than N + 1")
    q = np.full(N + 1, np.nan)
    q[1:] = qh[:N][::-1]  # q_n = q_hat_{N-n}, n = 1..N
    Sigma = np.empty(N + 1)
    Sigma[0] = sigma_v**2
    Sigma[1:] = sigma_v**2 * np.exp(-np.cumsum(np.log1p(q[1:])))
    q1 = q[1:]
    if regime == "baseline":
        psi1 = np.sqrt(q1 * Sigma[1:] / ((1.0 + q1) * sigma_u**2 * dt))
    else:
        psi1 = (M / (M - 1.0)) * np.sqrt(q1 * (1.0 + q1) * Sigma[1:] / (sigma_u**2 * dt))
    psi = np.full(N + 1, np.nan)
    psi[1:] = psi1
    alpha = np.empty(N + 1)
    alpha[1:] = (1.0 - M / (M - 2.0) * q1) / (2.0 * psi1)
    alpha[0] = _alpha_prev(alpha[1], psi[1], M)
    beta = np.full(N + 1, np.nan)
    beta[1:] = q1 / ((1.0 + q1) * psi1 * dt)
    gamma = np.full(N + 1, np.nan)
    gamma[1:] = (M - 2.0) / (M * (M - 1.0) * psi1)
    nu_inc = np.zeros(N + 1)
    nu_inc[1:] = beta[1:] * Sigma[:-1] * dt / (M * (M - 2.0))
    nu = _tail_sums(nu_inc)
    out = dict(q=q, Sigma=Sigma, psi=psi, alpha=alpha, beta=beta, gamma=gamma, nu=nu, dt=dt, N=N, M=M)
    ap = alpha[1:] * psi1
    gap = (M - 1.0) / (M - 2.0) - ap
    if regime == "baseline":
        out["rho"] = np.zeros(N + 1)
        out["rho"][0] = np.nan
        delta_inc = np.zeros(N + 1)
        delta_inc[1:] = alpha[1:] * psi1**2 * sigma_u**2 * dt
        out["delta"] = _tail_sums(delta_inc)
    else:
        rho = np.full(N + 1, np.nan)
        rho[1:] = 1.0 / M + (M - 1.0) / M * q1 / (1.0 + q1)  # (7.53)
        out["rho"] = rho
        eta = np.zeros(N + 1)
        eta[:-1] = -((M - 1.0) / (M - 2.0) + 2.0 / (M - 2.0) * ap) / (2.0 * gap)  # (2.27)
        xi = np.zeros(N + 1)
        xi[:-1] = ((M - 1.0) / (M - 2.0)) ** 2 * psi1 / (4.0 * gap)  # (2.27)
        delta_inc = np.zeros(N + 1)
        delta_inc[1:] = xi[1:] * sigma_u**2 * dt  # (2.26): delta_{n-1} = delta_n + xi_n sigma_u^2 dt
        out["eta"], out["xi"] = eta, xi
        out["delta"] = _tail_sums(delta_inc)
    return out


def _alpha_prev(alpha_n: float, psi_n: float, M: float) -> float:
    """alpha_{n-1} from alpha_n, psi_n, eq. (2.16)/(2.26)."""
    ap = alpha_n * psi_n
    return (1.0 + 4.0 / (M - 2.0) * ap) / (4.0 * psi_n * ((M - 1.0) / (M - 2.0) - ap))


def second_order_conditions_hold(eq: dict, M: float) -> bool:
    """Second-order conditions (2.17)/(2.29): (M-1)/(M-2) - alpha_n psi_n > 0 and psi_n > 0, n = 1..N."""
    psi = eq["psi"][1:]
    alpha = eq["alpha"][1:]
    return bool(np.all(psi > 0) and np.all((M - 1.0) / (M - 2.0) - alpha * psi > 0))


def direct_residuals(eq: dict, M: float, sigma_v: float, sigma_u: float, regime: str) -> dict[str, float]:
    """Max absolute residual of each equation of the recursive system (2.14)-(2.16) / (2.24)-(2.28).

    Residuals are scaled by the magnitude of the quantity they define so that they are comparable
    to machine precision.
    """
    dt = eq["dt"]
    psi, beta, gamma = eq["psi"][1:], eq["beta"][1:], eq["gamma"][1:]
    alpha, Sigma, rho = eq["alpha"], eq["Sigma"], eq["rho"][1:]
    a_n = alpha[1:]
    gap = (M - 1.0) / (M - 2.0) - a_n * psi
    res: dict[str, float] = {}

    def rel(lhs: np.ndarray, rhs: np.ndarray) -> float:
        return float(np.max(np.abs(lhs - rhs) / np.maximum(np.abs(rhs), 1e-300)))

    res["beta"] = rel(beta, (1.0 - 2.0 * a_n * psi) / (2.0 * psi * gap * dt))
    res["gamma"] = rel(gamma, (M - 2.0) / (M * (M - 1.0) * psi))
    if regime == "baseline":
        res["psi"] = rel(psi, beta * Sigma[1:] / sigma_u**2)
    else:
        res["psi"] = rel(psi, beta * Sigma[1:] / (sigma_u**2 * (1.0 - rho) ** 2))
        res["rho"] = rel(rho, ((M - 1.0) / (M - 2.0) - 2.0 * a_n * psi) / (2.0 * gap))
        eta_next = -((M - 1.0) / (M - 2.0) + 2.0 / (M - 2.0) * a_n * psi) / (2.0 * gap)
        res["eta"] = rel(eq["eta"][:-1], eta_next)
        res["xi"] = rel(eq["xi"][:-1], ((M - 1.0) / (M - 2.0)) ** 2 * psi / (4.0 * gap))
    res["Sigma"] = rel(Sigma[1:], (1.0 - psi * beta * dt) * Sigma[:-1])
    res["alpha"] = rel(alpha[:-1], (1.0 + 4.0 / (M - 2.0) * a_n * psi) / (4.0 * psi * gap))
    if regime == "baseline":
        d_inc = a_n * psi**2 * sigma_u**2 * dt
    else:
        d_inc = eq["xi"][1:] * sigma_u**2 * dt
    res["delta"] = float(np.max(np.abs(eq["delta"][:-1] - eq["delta"][1:] - d_inc)))
    res["nu"] = float(np.max(np.abs(eq["nu"][:-1] - eq["nu"][1:] - beta * Sigma[:-1] * dt / (M * (M - 2.0)))))
    res["alpha_N"] = float(abs(alpha[-1]))
    res["boundary"] = float(abs(Sigma[0] - sigma_v**2) + abs(eq["delta"][-1]) + abs(eq["nu"][-1]))
    return res


def solve_direct_system(N: int, M: float, sigma_v: float, sigma_u: float, regime: str,
                        start: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Solve the coupled direct system for (psi_1..psi_N) with a Newton-type root finder.

    Unknowns are psi_n, n = 1..N. For given psi the system (2.14)-(2.15) [or (2.24)-(2.25)] is
    evaluated as follows: alpha is obtained backward from alpha_N = 0 by (2.16); beta_n follows
    from (2.14); Sigma follows forward from Sigma_0 by (2.15). The residual is the violation of
    psi_n = beta_n Sigma_n / (sigma_u^2 (1-rho_n)^2) with rho_n from (2.28) (rho = 0 in the baseline).
    ``start`` supplies the initial guess (e.g. a perturbed q-based solution); the output is the
    solution found, an independent check of uniqueness against solve_equilibrium.
    """
    _check_inputs(M, sigma_v, sigma_u, regime)
    dt = 1.0 / N

    def unpack(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        alpha = np.zeros(N + 1)
        for n in range(N, 0, -1):
            alpha[n - 1] = _alpha_prev(alpha[n], psi[n - 1], M)
        ap = alpha[1:] * psi
        gap = (M - 1.0) / (M - 2.0) - ap
        beta = (1.0 - 2.0 * ap) / (2.0 * psi * gap * dt)
        rho = (((M - 1.0) / (M - 2.0) - 2.0 * ap) / (2.0 * gap)) if regime == "observable" else np.zeros(N)
        Sigma = np.empty(N + 1)
        Sigma[0] = sigma_v**2
        for n in range(1, N + 1):
            Sigma[n] = (1.0 - psi[n - 1] * beta[n - 1] * dt) * Sigma[n - 1]
        return alpha, beta, rho, Sigma

    def residual(psi: np.ndarray) -> np.ndarray:
        _, beta, rho, Sigma = unpack(psi)
        return psi - beta * Sigma[1:] / (sigma_u**2 * (1.0 - rho) ** 2)

    sol = root(residual, start["psi"][1:], method="hybr", tol=1e-13)
    if not sol.success:
        raise RuntimeError(f"direct system root solve failed: {sol.message}")
    psi = sol.x
    alpha, beta, rho, Sigma = unpack(psi)
    return dict(psi=psi, alpha=alpha, beta=beta, rho=rho, Sigma=Sigma, residual=np.abs(residual(psi)))


def informed_profit_t0(eq: dict, sigma_v: float, sigma_u: float) -> float:
    """Informed trader's expected profit at t = 0: value function (2.12) / (2.23) at v_bar_0 = 0.

    baseline: alpha_0 sigma_v^2 + delta_0; observable: alpha_0 sigma_v^2 + xi_0 sigma_u^2 dt + delta_0.
    """
    val = eq["alpha"][0] * sigma_v**2 + eq["delta"][0]
    if "xi" in eq:
        val += eq["xi"][0] * sigma_u**2 * eq["dt"]
    return float(val)


def market_maker_profit_t0(eq: dict) -> float:
    """Expected profit of each market maker at t = 0: nu_0 of (2.13) / (2.22)."""
    return float(eq["nu"][0])
