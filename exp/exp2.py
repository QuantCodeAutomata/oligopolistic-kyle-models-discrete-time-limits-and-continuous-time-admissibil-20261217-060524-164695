"""Experiment 2: discrete-time noise-observable equilibrium (Theorem 2.6). ``python -m exp.exp2``"""
from __future__ import annotations

from exp.exp1 import run
from src.reporting import parse_args


def main() -> None:
    args = parse_args("exp_2: noise-observable discrete-time equilibrium")
    run("observable", "exp2", args.full)


if __name__ == "__main__":
    main()
