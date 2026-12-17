"""Unit tests for the continuous-time equilibria (Theorems 3.3 and 4.2) and process-level convergence."""
import numpy as np
import pytest

from data.generate_synthetic import draw_continuous_inputs, draw_discrete_inputs
from src.continuous_time import (belief_paths, covariation, equilibrium_parameters, informed_strategy,
                                 wealth_informed, wealth_market_maker)
from src.kyle_discrete import solve_equilibrium
from src.process_convergence import coupled_errors

SV, SU = 1.0, 1.0


@pytest.mark.parametrize("M", [3, 5, 10])
def test_profit_table_values(M):
    fv = equilibrium_parameters(M, SV, SU, "baseline")
    un = equilibrium_parameters(M, SV, SU, "observable")
    assert fv["Pi_I"] == pytest.approx(SV * SU)
    assert fv["Pi_M"] == pytest.approx(SV * SU / (M * (M - 2)))
    assert un["Pi_I"] == pytest.approx((M - 1) ** 2 / (M * (M - 2)) * SV * SU)
    assert un["Pi_M"] == pytest.approx((M - 1) / (M**2 * (M - 2)) * SV * SU)
    assert un["Pi_I"] - fv["Pi_I"] == pytest.approx(fv["Pi_M"])  # shift equals one market maker's profit
    for p in (fv, un):
        assert p["Pi_N"] == pytest.approx(-(M - 1) / (M - 2) * SV * SU)
    assert fv["psi"] == pytest.approx(SV / SU)
    assert un["psi"] == pytest.approx(M * SV / ((M - 1) * SU)) and un["rho"] == pytest.approx(1 / M)


def test_belief_bridge_and_identities(rng):
    M, K, n = 5, 400, 4000
    v, du, dI = draw_continuous_inputs(n, K, SV, SU, rng)
    vbar = belief_paths(v, du, dI, SV, SU)
    assert np.all(vbar[:, 0] == 0) and np.all(vbar[:, -1] == v)  # full revelation
    par = equilibrium_parameters(M, SV, SU, "observable")
    s = informed_strategy(vbar, du, par["psi"])
    np.testing.assert_allclose(vbar, par["psi"] * s["w"], atol=1e-12)
    # belief is a bridge: Var(vbar_{1/2}) = sigma_v^2 / 4 + sigma_v^2 / 4 (t^2 + t(1-t) = t)
    assert vbar[:, K // 2].var() == pytest.approx(0.5 * SV**2, rel=0.08)


def test_covariation_of_strategy_with_noise(rng):
    M, K, n = 5, 2000, 400
    v, du, dI = draw_continuous_inputs(n, K, SV, SU, rng)
    vbar = belief_paths(v, du, dI, SV, SU)
    for regime in ("baseline", "observable"):
        par = equilibrium_parameters(M, SV, SU, regime)
        s = informed_strategy(vbar, du, par["psi"])
        xu = covariation(s["x"], s["u"]).mean()
        assert xu == pytest.approx(par["cov_xu"], abs=0.08)
    assert equilibrium_parameters(M, SV, SU, "observable")["cov_xu"] == pytest.approx(-SU**2 / M)


@pytest.mark.parametrize("regime", ["baseline", "observable"])
def test_wealth_objectives_close_to_expected_profits(regime, rng):
    M, K, n = 5, 1000, 20000
    par = equilibrium_parameters(M, SV, SU, regime)
    v, du, dI = draw_continuous_inputs(n, K, SV, SU, rng)
    vbar = belief_paths(v, du, dI, SV, SU)
    s = informed_strategy(vbar, du, par["psi"])
    wi = wealth_informed(v, vbar, s["x"], s["w"], par["gamma_sigma"])
    wm = wealth_market_maker(v, vbar, -s["w"] / M, s["w"], par["gamma_minus_m"])
    assert abs(wi.mean() - par["Pi_I"]) < 5 * wi.std() / np.sqrt(n) + 0.03
    assert abs(wm.mean() - par["Pi_M"]) < 5 * wm.std() / np.sqrt(n) + 0.03


def test_coupled_discrete_to_continuous_errors_shrink(rng):
    M = 5
    sup = {}
    for N in (20, 200):
        eq = solve_equilibrium(N, M, SV, SU, "observable")
        v, du_fine, dI = draw_continuous_inputs(100, N * 10, SV, SU, rng)
        vbar = belief_paths(v, du_fine, dI, SV, SU)
        out = coupled_errors(eq, "observable", SV, SU, v, du_fine, vbar)
        sup[N] = out["P_minus_Vbar"].mean()
        assert np.all(out["Vbar"] >= 0)
    assert sup[200] < sup[20]


def test_discrete_inputs_shapes(rng):
    v, du = draw_discrete_inputs(10, 7, SV, SU, rng)
    assert v.shape == (10,) and du.shape == (10, 7)
