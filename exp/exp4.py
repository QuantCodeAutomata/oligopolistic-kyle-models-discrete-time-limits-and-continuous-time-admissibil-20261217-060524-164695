"""Experiment 4: convergence rates of the noise-observable coefficients (Theorem 2.8). ``python -m exp.exp4``"""
from __future__ import annotations

from exp.exp3 import run
from src.reporting import parse_args


def main() -> None:
    parse_args("exp_4: noise-observable coefficient convergence rates")
    run("observable", "exp4")


if __name__ == "__main__":
    main()
