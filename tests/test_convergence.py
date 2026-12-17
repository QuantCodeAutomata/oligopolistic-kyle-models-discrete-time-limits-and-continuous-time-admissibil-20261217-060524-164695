"""Tests of the convergence-rate machinery (Theorems 2.4 and 2.8)."""
import numpy as np
import pytest

from src.convergence import (GROUP_RATE1, GROUP_RATE_LOG, coefficient_limits, loglog_slope, q_diagnostics,
                             rate_factor, rate_groups, sup_errors)
from src.kyle_discrete import qhat_sequence, solve_equilibrium

SV, SU, M = 1.0, 1.0, 5


@pytest.mark.parametrize("regime", ["baseline", "observable"])
def test_sup_errors_decrease_and_normalised_bounded(regime):
    errs = {}
    for N in (64, 256, 1024):
        qh = qhat_sequence(M, N, regime)
        eq = solve_equilibrium(N, M, SV, SU, regime, qhat=qh)
        errs[N] = sup_errors(eq, qh, 0.9, SV, SU, regime)
    groups = rate_groups(regime)
    for group, names in groups.items():
        for name in names:
            e = [errs[N][name] for N in (64, 256, 1024)]
            assert e[2] < e[0]
            norm = [errs[N][name] * N / rate_factor(group, N) for N in (64, 256, 1024)]
            assert max(norm) < 50 * min(norm) + 1.0  # bounded, not growing without limit


def test_limits_keys_match_groups():
    for regime in ("baseline", "observable"):
        lim = coefficient_limits(M, SV, SU, regime)
        names = {n for g in rate_groups(regime).values() for n in g}
        assert names <= set(lim)
    assert coefficient_limits(M, SV, SU, "observable")["psi"](0.3) == pytest.approx(M * SV / ((M - 1) * SU))


def test_loglog_slope_recovers_known_rate():
    N = 2.0 ** np.arange(6, 16)
    err = 3.0 * np.log(N) / N
    assert loglog_slope(N, err, GROUP_RATE_LOG) == pytest.approx(1.0)
    assert loglog_slope(N, 2.0 / N, GROUP_RATE1) == pytest.approx(1.0)


@pytest.mark.parametrize("regime", ["baseline", "observable"])
def test_q_diagnostics_bounds(regime):
    qh = qhat_sequence(M, 2000, regime)
    d = q_diagnostics(qh, regime)
    assert d["bounds_hold"]
    assert np.isfinite(d["max_normalised"])
