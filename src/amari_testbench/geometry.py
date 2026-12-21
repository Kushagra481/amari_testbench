"""Rotation and rigid-transform helpers.

Convention: ``T_a_b`` maps coordinates in frame b to frame a. Camera poses are
``T_world_camera``. Quaternions are ordered (x, y, z, w).
"""

from __future__ import annotations

import numpy as np


def quaternions_to_matrices(quaternions: np.ndarray) -> np.ndarray:
    """Convert (N, 4) xyzw quaternions to (N, 3, 3) rotation matrices."""
    unit = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    x, y, z, w = unit.T

    row_0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1)
    row_1 = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1)
    row_2 = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)

    return np.stack([row_0, row_1, row_2], axis=-2)


def matrices_to_quaternions(rotations: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) rotation matrices to (N, 4) xyzw quaternions.

    Each quaternion is the dominant eigenvector of Bar-Itzhack's symmetric 4x4
    matrix. Unlike the trace formula this is stable near 180 degrees.
    """
    r = rotations
    k = np.zeros((len(r), 4, 4))

    k[:, 0, 0] = r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]
    k[:, 1, 1] = r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]
    k[:, 2, 2] = r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]
    k[:, 3, 3] = r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]

    k[:, 0, 1] = k[:, 1, 0] = r[:, 0, 1] + r[:, 1, 0]
    k[:, 0, 2] = k[:, 2, 0] = r[:, 0, 2] + r[:, 2, 0]
    k[:, 1, 2] = k[:, 2, 1] = r[:, 1, 2] + r[:, 2, 1]
    k[:, 0, 3] = k[:, 3, 0] = r[:, 2, 1] - r[:, 1, 2]
    k[:, 1, 3] = k[:, 3, 1] = r[:, 0, 2] - r[:, 2, 0]
    k[:, 2, 3] = k[:, 3, 2] = r[:, 1, 0] - r[:, 0, 1]

    # eigh sorts eigenvalues in ascending order, so the last vector is dominant.
    quaternions = np.linalg.eigh(k)[1][:, :, -1]

    # q and -q are the same rotation; pick w >= 0 for deterministic output.
    signs = np.where(quaternions[:, 3:] < 0, -1.0, 1.0)
    return quaternions * signs


def rotation_from_vector(vector: np.ndarray) -> np.ndarray:
    """Return the 3x3 rotation for an axis-angle vector in radians (Rodrigues)."""
    angle = float(np.linalg.norm(vector))

    if angle < 1e-12:
        return np.eye(3)

    x, y, z = np.asarray(vector) / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def rotation_angles_deg(rotations: np.ndarray) -> np.ndarray:
    """Return the geodesic angle, in degrees, of each (N, 3, 3) rotation.

    atan2 of sine and cosine is used because arccos loses about half of its
    significant digits near zero, which is exactly where good SLAM lives.
    """
    axis = np.stack(
        [
            rotations[:, 2, 1] - rotations[:, 1, 2],
            rotations[:, 0, 2] - rotations[:, 2, 0],
            rotations[:, 1, 0] - rotations[:, 0, 1],
        ],
        axis=-1,
    )
    sine = 0.5 * np.linalg.norm(axis, axis=-1)
    cosine = 0.5 * (np.trace(rotations, axis1=1, axis2=2) - 1.0)

    return np.degrees(np.arctan2(sine, cosine))


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Assemble a 4x4 homogeneous transform."""
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to (N, 3) points."""
    return points @ transform[:3, :3].T + transform[:3, 3]
