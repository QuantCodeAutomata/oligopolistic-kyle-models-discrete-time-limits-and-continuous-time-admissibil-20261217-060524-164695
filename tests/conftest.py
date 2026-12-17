"""Shared fixtures: synthetic inputs only (the model uses no market data)."""
import numpy as np
import pytest

from data.generate_synthetic import make_rng


@pytest.fixture
def rng() -> np.random.Generator:
    return make_rng(12345)
