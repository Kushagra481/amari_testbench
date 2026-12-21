"""Fixtures shared by the test modules."""

from pathlib import Path

import numpy as np
import pytest

from amari_testbench.geometry import rotation_from_vector
from amari_testbench.ingestion.trajectory_loader import Trajectory
from amari_testbench.synthetic_data import generate_run


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


@pytest.fixture
def trajectory() -> Trajectory:
    """A curved, non-planar 6-DoF trajectory."""
    time = np.linspace(0.0, 5.0, 60)
    positions = np.stack([np.cos(time), np.sin(2 * time), 0.3 * time], axis=1)
    rotations = np.stack([rotation_from_vector(np.array([0.1 * t, 0.4 * t, -0.2 * t])) for t in time])
    return Trajectory(time, positions, rotations)


@pytest.fixture(scope="session")
def synthetic_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """One short run per policy. Tests must not modify these directories."""
    root = tmp_path_factory.mktemp("runs")
    return {
        policy: generate_run(root / policy, policy, frames=40)
        for policy in ("no_pruning", "fifo", "information_aware")
    }
