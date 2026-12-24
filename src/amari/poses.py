"""Small helpers for rigid poses and pinhole geometry.

Naming: ``T_wc`` maps camera to world, ``T_cw`` maps world to camera.
Intrinsics are always the vector (fx, fy, cx, cy).
"""

from __future__ import annotations

import numpy as np


def invert(transform: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 transform."""
    rotation, translation = transform[:3, :3], transform[:3, 3]
    inverse = np.eye(4)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def project(T_cw: np.ndarray, points: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points. Returns pixels (N, 2) and depths (N,).

    Pixels are meaningless where the depth is not positive; callers must check.
    """
    camera = points @ T_cw[:3, :3].T + T_cw[:3, 3]
    depth = camera[:, 2]
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    return camera[:, :2] / safe[:, None] * intrinsics[:2] + intrinsics[2:], depth


def backproject(T_wc: np.ndarray, pixels: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Lift pixels with known depth to world points."""
    rays = (pixels - intrinsics[2:]) / intrinsics[:2]
    camera = np.column_stack([rays * depth[:, None], depth])
    return camera @ T_wc[:3, :3].T + T_wc[:3, 3]


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Return the angle of a 3x3 rotation matrix."""
    # atan2 stays accurate for tiny angles, where arccos of the trace does not.
    axis = rotation[[2, 0, 1], [1, 2, 0]] - rotation[[1, 2, 0], [2, 0, 1]]
    return float(np.degrees(np.arctan2(np.linalg.norm(axis), np.trace(rotation) - 1.0)))


def pixel_grid(height: int, width: int, step: int = 1) -> np.ndarray:
    """Pixel coordinates (x, y) of a regular grid, shape (N, 2)."""
    y, x = np.mgrid[step // 2 : height : step, step // 2 : width : step]
    return np.column_stack([x.ravel(), y.ravel()])
