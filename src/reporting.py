"""Output helpers: aggregate tables (.csv) and static figures (.png) go directly into results/."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402


def results_path(name: str) -> Path:
    """Path of a file inside the flat results directory (created on demand)."""
    out = Path(config.RESULTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    return out / name


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Write an aggregate summary table (rows indexed by parameter setting, never by date) as csv."""
    path = results_path(name)
    df.to_csv(path, index=False, float_format="%.10g")
    return path


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Save a static png figure."""
    path = results_path(name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def parse_args(description: str) -> argparse.Namespace:
    """Command-line flags shared by all experiments: --full selects the paper configuration."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--full", action="store_true", help="run the paper configuration")
    return parser.parse_args()
