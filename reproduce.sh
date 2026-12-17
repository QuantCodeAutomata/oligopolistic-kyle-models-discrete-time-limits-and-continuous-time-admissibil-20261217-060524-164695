#!/usr/bin/env bash
# Runs the tests and all experiments (full configuration); outputs go to results/.
set -e
python -m pytest -q
for e in exp1 exp2 exp3 exp4 exp5 exp6 exp7 exp8; do
  python -m exp.$e --full
done
