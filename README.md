# Oligopolistic Kyle Models: Discrete-Time Limits and Continuous-Time Admissibility

Replication of Seongjin Kim, Jin Hyuk Choi and Byung Hwa Lim, *Oligopolistic Kyle Models: Discrete-Time Limits and
Continuous-Time Admissibility*, arXiv:2612.25661v1 [q-fin.TR], 16 Dec 2026.

The paper studies Kyle models with M >= 3 competing market makers in which the informed trader either cannot
observe the noise trades (baseline, Theorem 2.2) or observes them (Theorem 2.6). It proves convergence of the N-period
linear equilibria as N -> infinity (Theorems 2.4, 2.8, 5.1, 5.3) to continuous-time equilibria that depend on the
admissibility class of the informed trader's strategy: finite variation (Theorem 4.2) or unrestricted (Theorem 3.3).
Section 6 (Table 1) compares profits, price impacts and price autocorrelation.

The model is purely theoretical: all inputs are model parameters and synthetic Gaussian draws
(`data/generate_synthetic.py`); no market data is used.

## Experiments

| Module | Content (paper reference) |
|---|---|
| `exp.exp1` | N-period baseline equilibrium: recursion (2.14)-(2.17), q-construction (7.15), simulation, profits (2.12)-(2.13) |
| `exp.exp2` | N-period noise-observable equilibrium: (2.24)-(2.29), q-construction (7.40), simulation, profits (2.23) |
| `exp.exp3` | Convergence rates of the baseline coefficients (Theorem 2.4, (7.27)) |
| `exp.exp4` | Convergence rates of the noise-observable coefficients (Theorem 2.8, (7.51)-(7.53)) |
| `exp.exp5` | Continuous-time unrestricted equilibrium (Theorem 3.3) |
| `exp.exp6` | Continuous-time finite-variation equilibrium (Theorem 4.2) |
| `exp.exp7` | Process-level convergence and quadratic covariations (Theorems 5.1, 5.3) |
| `exp.exp8` | Price impact, profits across regimes (Table 1), price autocorrelation (Section 6) |

## Usage

```
pip install -r requirements.txt
python -m pytest                 # all tests
python -m exp.exp1 --full        # one experiment, full configuration
./reproduce.sh                   # tests and all experiments
```

Parameters live in `src/config.py` (a paper value `*_PAPER` and an executed value `*_RUN` for scalable counts).
Tables (`.csv`) and static figures (`.png`) are written to `results/`; findings and deviations are in `results/RESULTS.md`.
