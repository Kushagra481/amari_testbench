"""Stage 5: Fisher information of the camera pose.

For Gaussian pixel noise, the Fisher information of a pose is J^T W J, with J
the measurement Jacobians at the estimate. It says how strongly the measurements
constrain each direction of motion. This module only analyses that matrix; the
backend decides what to do with the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import InformationConfig

RELATIVE_RANK_TOLERANCE = 1e-9


@dataclass
class InformationReport:
    """Scalar diagnostics of one pose information matrix."""

    rank: int
    min_eigenvalue: float
    condition_number: float
    log_det: float  # -inf if the matrix is singular
    well_constrained: bool


def analyse(information: np.ndarray, depth_scale: float, config: InformationConfig) -> InformationReport:
    """Analyse a 6x6 information matrix ordered (translation, rotation).

    Translation is measured in metres and rotation in radians, so the raw
    eigenvalues mix units. Multiplying translation by the median scene depth
    expresses both as image motion, which makes the values comparable.
    """
    # Substituting t = depth * t' multiplies the translation Jacobian by the depth.
    scale = np.array([depth_scale] * 3 + [1.0] * 3)
    scaled = information * np.outer(scale, scale)
    eigenvalues = np.linalg.eigvalsh(0.5 * (scaled + scaled.T))
    smallest, largest = float(eigenvalues[0]), float(eigenvalues[-1])

    if largest <= 0:
        return InformationReport(0, 0.0, float("inf"), float("-inf"), False)

    positive = eigenvalues > RELATIVE_RANK_TOLERANCE * largest
    full_rank = bool(positive.all())
    condition = largest / smallest if full_rank else float("inf")
    log_det = float(np.log(eigenvalues).sum()) if full_rank else float("-inf")
    constrained = full_rank and smallest >= config.min_eigenvalue and condition <= config.max_condition

    return InformationReport(int(positive.sum()), max(smallest, 0.0), condition, log_det, constrained)
