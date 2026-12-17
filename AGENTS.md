# Guide for coding agents

Implements Kim, Choi, Lim, *Oligopolistic Kyle Models: Discrete-Time Limits and Continuous-Time Admissibility*
(arXiv:2612.25661v1). Synthetic data only; no market data, no API keys.

## Layout
- `src/` flat library: `kyle_discrete.py` (q-recursion and coefficients for both regimes), `simulation.py`
  (forward discrete simulation), `verification.py` (identity checks), `convergence.py` (rates),
  `continuous_time.py` (Theorems 3.3/4.2 simulation), `process_convergence.py` (Theorems 5.1/5.3),
  `reporting.py` (argument parsing, tables, figures), `config.py` (all parameters).
- `exp/exp1.py` ... `exp/exp8.py`: experiment scripts using `src/`.
- `data/generate_synthetic.py`: all random draws. `tests/`: pytest tests on synthetic inputs. `results/`: tables, figures, `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (equivalently `python -m pytest -m "not market_data"`; there are no market-data tests)
- Experiments: `python -m exp.expN` (reduced) or `python -m exp.expN --full` (paper configuration); `./reproduce.sh` runs everything.

## Conventions
- Parameters only in `src/config.py`; random draws only through `data/generate_synthetic.py`.
- Run from the repository root; no `sys.path` edits.
- `results/` holds aggregate tables and `.png` figures only; never time series or `.html`.
- If market data is ever added, API keys go in an uncommitted `.env`.
- Re-running an experiment overwrites its files in `results/`; numbers and verdicts in `results/RESULTS.md` must be checked
  against the new files and updated by hand.
