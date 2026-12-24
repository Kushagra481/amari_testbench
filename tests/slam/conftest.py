"""Tests of the SLAM pipeline. They need the Linux environment (scripts/setup_env.sh)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

# Without the SLAM environment (for example on native Windows), skip collection
# of this directory, so that the tests of the evaluation testbench still run.
if any(importlib.util.find_spec(name) is None for name in ("torch", "cv2", "amari.amari_core")):
    collect_ignore_glob = ["test_*.py"]

INTRINSICS = np.array([500.0, 500.0, 320.0, 240.0])


def make_pose(rotation_vector, translation) -> np.ndarray:
    """4x4 transform from a rotation vector and a translation."""
    import cv2

    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.asarray(rotation_vector, float))[0]
    pose[:3, 3] = translation
    return pose


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def needs_gpu() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs an NVIDIA GPU")
