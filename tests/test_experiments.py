"""Integration tests of the experiment workflows on reduced configurations (outputs go to a temp directory)."""
import pytest

from exp import exp1, exp3, exp5, exp6, exp7, exp8
from src import config


@pytest.fixture
def reduced(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(config, "EXP12_N_GRID", [10, 20])
    monkeypatch.setattr(config, "EXP12_N_PATHS_RUN", 4000)
    monkeypatch.setattr(config, "EXP34_K_MAX", 9)
    monkeypatch.setattr(config, "EXP34_M_LIST", [3, 5])
    monkeypatch.setattr(config, "EXP34_RATE_N_MIN", 16)
    monkeypatch.setattr(config, "EXP56_K_RUN", 200)
    monkeypatch.setattr(config, "EXP56_N_PATHS_RUN", 500)
    monkeypatch.setattr(config, "EXP56_K_CONVERGENCE", [50, 100])
    monkeypatch.setattr(config, "EXP7_N_GRID", [10, 20])
    monkeypatch.setattr(config, "EXP7_M_LIST", [3])
    monkeypatch.setattr(config, "EXP7_SUBSTEPS", 10)
    monkeypatch.setattr(config, "EXP7_N_PATHS_RUN", 40)
    monkeypatch.setattr(config, "EXP7_BATCH", 20)
    monkeypatch.setattr(config, "EXP8_N_GRID", [10, 20])
    monkeypatch.setattr(config, "EXP8_M_LIST", [3, 5])
    monkeypatch.setattr(config, "EXP8_M_MC", [3])
    monkeypatch.setattr(config, "EXP8_N_PATHS_RUN", 2000)
    monkeypatch.setattr(config, "EXP8_N_PATHS_PROFIT", 2000)
    monkeypatch.setattr(config, "EXP8_N_PATHS_DECOMP", 200)
    monkeypatch.setattr(config, "EXP8_N_DECOMP", 20)
    return tmp_path


@pytest.mark.parametrize("regime,tag", [("baseline", "exp1"), ("observable", "exp2")])
def test_exp1_exp2_equilibrium_checks(reduced, regime, tag):
    table = exp1.run(regime, tag, full=False)
    assert (table["clearing_error_max"] < 1e-12).all()
    assert (table["direct_residual_max"] < 1e-9).all()
    assert (table[["informed_z", "mm_z"]].abs() < 5).all().all()
    assert (reduced / f"{tag}_summary.csv").exists()


def test_exp3_runs_and_saves(reduced):
    exp3.run("baseline", "exp3")
    assert (reduced / "exp3_errors.csv").exists() and (reduced / "exp3_rates.csv").exists()


def test_exp5_exp6_moments(reduced):
    for regime in ("baseline", "observable"):
        mom = exp5.simulate_moments(regime, 200, 500, 1)
        assert mom["W_I"] > 0 and mom["W_M"] > 0
    comp = exp6.compare_regimes(full=False)
    assert len(comp) == 8 and comp["z"].abs().max() < 6


def test_exp7_runs_and_saves(reduced):
    exp7.run(full=False)
    assert (reduced / "exp7_summary.csv").exists()


def test_exp8_parts(reduced):
    a = exp8.part_a(full=False)
    assert (a["max_err_temporary_impact"] < 1e-12).all()
    b = exp8.part_b(full=False)
    assert len(b) > 0
    c = exp8.part_c(full=False)
    assert (c["theory_mid"] < 0).all()
    d = exp8.part_d()
    assert (d["sup_err_vs_linear"] < 0.2).all()
