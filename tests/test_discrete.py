"""Unit tests for the discrete-time equilibria (Theorems 2.2 and 2.6) and their simulation."""
import numpy as np
import pytest

from data.generate_synthetic import draw_discrete_inputs
from src.kyle_discrete import (REGIMES, direct_residuals, informed_profit_t0, market_maker_profit_t0,
                               qhat_sequence, second_order_conditions_hold, solve_direct_system,
                               solve_equilibrium)
from src.simulation import (kalman_gain, market_clearing_error, price_autocorrelation_theory, profits,
                            simulate_discrete)

SV, SU = 1.0, 1.0


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("M,N", [(3, 10), (5, 50), (10, 200)])
def test_q_sequence_properties(regime, M, N):
    qh = qhat_sequence(M, N, regime)
    assert qh[0] == pytest.approx((M - 2) / M)
    assert np.all(np.diff(qh) < 0) and np.all(qh[1:] > 0)
    eq = solve_equilibrium(N, M, SV, SU, regime)
    assert eq["q"][N] == pytest.approx((M - 2) / M)
    assert np.all(np.diff(eq["q"][1:]) > 0)  # q_n increases in n (q_n = qhat_{N-n})


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("M,N", [(3, 10), (5, 100), (20, 50)])
def test_direct_system_residuals_and_soc(regime, M, N):
    eq = solve_equilibrium(N, M, SV, SU, regime)
    assert second_order_conditions_hold(eq, M)
    res = direct_residuals(eq, M, SV, SU, regime)
    assert max(res.values()) < 1e-9
    assert eq["Sigma"][0] == SV**2 and np.all(np.diff(eq["Sigma"]) < 0)
    assert eq["alpha"][N] == 0 and eq["delta"][N] == 0 and eq["nu"][N] == 0


@pytest.mark.parametrize("regime", REGIMES)
def test_direct_root_finder_matches_q_construction(regime):
    eq = solve_equilibrium(10, 5, SV, SU, regime)
    start = {"psi": eq["psi"] * (1.0 + 0.05 * np.cos(np.arange(11)))}
    direct = solve_direct_system(10, 5, SV, SU, regime, start)
    np.testing.assert_allclose(direct["psi"], eq["psi"][1:], rtol=1e-8)


def test_noise_observable_rho_range_and_psi_limit():
    M, N = 5, 500
    eq = solve_equilibrium(N, M, SV, SU, "observable")
    assert np.all(eq["rho"][1:] >= 0) and np.all(eq["rho"][1:] <= 1)
    assert eq["rho"][N // 2] == pytest.approx(1 / M, abs=5e-3)
    assert eq["psi"][N // 2] == pytest.approx(M * SV / ((M - 1) * SU), rel=5e-3)
    base = solve_equilibrium(N, M, SV, SU, "baseline")
    assert np.all(base["rho"][1:] == 0)
    assert base["psi"][N // 2] == pytest.approx(SV / SU, rel=2e-2)


@pytest.mark.parametrize("regime", REGIMES)
def test_simulation_identities(regime, rng):
    M, N = 5, 40
    eq = solve_equilibrium(N, M, SV, SU, regime)
    v, du = draw_discrete_inputs(2000, N, SV, SU, rng)
    sim = simulate_discrete(eq, regime, v, du)
    assert market_clearing_error(sim, M) < 1e-12
    np.testing.assert_allclose(sim["dvbar"], eq["psi"][1:] * sim["dw"], atol=1e-12)
    # price = belief + temporary impact psi dw / (M-2)
    np.testing.assert_allclose(sim["p"] - sim["vbar"][:, 1:], eq["psi"][1:] * sim["dw"] / (M - 2), atol=1e-12)
    # Kalman gain equals psi
    np.testing.assert_allclose(kalman_gain(eq, SU)[1:], eq["psi"][1:], rtol=1e-10)
    # Var(dvbar_n) = Sigma_{n-1} - Sigma_n
    var = (sim["dvbar"] ** 2).mean(axis=0)
    np.testing.assert_allclose(var, eq["Sigma"][:-1] - eq["Sigma"][1:], rtol=0.15)


@pytest.mark.parametrize("regime", REGIMES)
def test_profits_match_value_functions(regime, rng):
    M, N = 5, 20
    eq = solve_equilibrium(N, M, SV, SU, regime)
    v, du = draw_discrete_inputs(100000, N, SV, SU, rng)
    pr = profits(simulate_discrete(eq, regime, v, du), v)
    se_i = pr["informed"].std() / np.sqrt(len(v))
    se_m = pr["market_maker"].std() / np.sqrt(len(v))
    assert abs(pr["informed"].mean() - informed_profit_t0(eq, SV, SU)) < 4 * se_i
    assert abs(pr["market_maker"].mean() - market_maker_profit_t0(eq)) < 4 * se_m


def test_price_autocorrelation_negative_and_limit():
    for regime in REGIMES:
        for M in (3, 5, 10):
            eq = solve_equilibrium(400, M, SV, SU, regime)
            ac = price_autocorrelation_theory(eq)
            assert np.all(ac < 0)
            assert ac[200] == pytest.approx(-(M - 1) / ((M - 1) ** 2 + 1), abs=1e-4)
    assert -(1000 - 1) / ((1000 - 1) ** 2 + 1) > -2e-3  # vanishes as M grows


def test_input_validation():
    with pytest.raises(ValueError):
        solve_equilibrium(10, 2, SV, SU, "baseline")
    with pytest.raises(ValueError):
        solve_equilibrium(1, 5, SV, SU, "baseline")
    with pytest.raises(ValueError):
        solve_equilibrium(10, 5, SV, SU, "other")
    with pytest.raises(ValueError):
        solve_equilibrium(10, 5, -1.0, SU, "baseline")
