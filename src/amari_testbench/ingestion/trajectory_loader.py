"""Load camera trajectories from CSV, TUM text or NumPy files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import InputError
from ..geometry import quaternions_to_matrices

POSITION_COLUMNS = ["timestamp", "tx", "ty", "tz"]
QUATERNION_COLUMNS = ["qx", "qy", "qz", "qw"]
POSE_COLUMNS = POSITION_COLUMNS + QUATERNION_COLUMNS

# Text exports round quaternions, so allow small norm errors but no more:
# a large deviation means the columns are wrong, not merely imprecise.
QUATERNION_NORM_TOLERANCE = 0.05


@dataclass
class Trajectory:
    """Camera poses ``T_world_camera`` in strictly increasing time order.

    Attributes:
        timestamps: (N,) seconds.
        positions: (N, 3) camera centres in metres.
        rotations: (N, 3, 3) camera-to-world rotations, or None when the source
            file holds positions only.
        warnings: Non-fatal issues found while loading.
    """

    timestamps: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.timestamps)


def load_trajectory(path: Path) -> Trajectory:
    """Load and validate a trajectory.

    Supported layouts:
        * ``.csv`` with the header ``timestamp,tx,ty,tz[,qx,qy,qz,qw]``
        * ``.txt`` in the TUM RGB-D format (whitespace separated, # comments)
        * ``.npy`` holding an (N, 4) or (N, 8) array in the same column order

    Raises:
        InputError: If the file is malformed.
    """
    values = _read_values(path)
    warnings: list[str] = []

    if len(values) == 0:
        raise InputError(f"{path}: trajectory is empty")

    values = _drop_lost_poses(values, path, warnings)
    values = _sort_and_deduplicate(values, path, warnings)
    rotations = _parse_rotations(values[:, 4:], path) if values.shape[1] == 8 else None

    return Trajectory(values[:, 0], values[:, 1:4], rotations, warnings)


def _read_values(path: Path) -> np.ndarray:
    """Read the file as an (N, 4) or (N, 8) float array."""
    try:
        if path.suffix == ".csv":
            values = _read_csv(path)
        elif path.suffix == ".txt":
            values = np.loadtxt(path, comments="#", ndmin=2)
        elif path.suffix == ".npy":
            values = np.load(path, allow_pickle=False).astype(float)
        else:
            raise InputError(f"{path}: unsupported trajectory format '{path.suffix}'")
    except (ValueError, OSError) as error:
        raise InputError(f"{path}: cannot parse trajectory: {error}") from error

    if values.ndim != 2 or values.shape[1] not in (4, 8):
        raise InputError(f"{path}: expected 4 or 8 columns, got array of shape {values.shape}")

    return values


def _read_csv(path: Path) -> np.ndarray:
    """Read a CSV by column name, so column order in the file is irrelevant."""
    frame = pd.read_csv(path, skipinitialspace=True)
    missing = [name for name in POSITION_COLUMNS if name not in frame]

    if missing:
        raise InputError(f"{path}: missing column(s) {missing}; found {list(frame.columns)}")

    present = [name for name in QUATERNION_COLUMNS if name in frame]

    # A partial quaternion is a broken export, not a position-only trajectory.
    if present and len(present) != 4:
        raise InputError(f"{path}: incomplete quaternion, found only {present}")

    return frame[POSE_COLUMNS if present else POSITION_COLUMNS].to_numpy(dtype=float)


def _drop_lost_poses(values: np.ndarray, path: Path, warnings: list[str]) -> np.ndarray:
    """Remove rows with non-finite values, the usual marker for lost tracking."""
    if not np.isfinite(values[:, 0]).all():
        raise InputError(f"{path}: timestamps must be finite")

    valid = np.isfinite(values).all(axis=1)

    if not valid.any():
        raise InputError(f"{path}: no valid poses")

    if not valid.all():
        warnings.append(f"{path.name}: dropped {np.sum(~valid)} pose(s) with non-finite values")

    return values[valid]


def _sort_and_deduplicate(values: np.ndarray, path: Path, warnings: list[str]) -> np.ndarray:
    """Enforce strictly increasing timestamps."""
    if np.any(np.diff(values[:, 0]) < 0):
        warnings.append(f"{path.name}: timestamps were not sorted; poses were reordered")
        values = values[np.argsort(values[:, 0], kind="stable")]

    repeated = np.concatenate([[False], np.diff(values[:, 0]) == 0])

    if repeated.any():
        # Identical repeats are harmless. Conflicting ones are ambiguous.
        previous = np.roll(values, 1, axis=0)

        if not np.array_equal(values[repeated], previous[repeated]):
            raise InputError(f"{path}: conflicting poses share the same timestamp")

        warnings.append(f"{path.name}: dropped {repeated.sum()} duplicated pose(s)")
        values = values[~repeated]

    return values


def _parse_rotations(quaternions: np.ndarray, path: Path) -> np.ndarray:
    """Convert quaternions after checking that they really are unit length."""
    norms = np.linalg.norm(quaternions, axis=1)
    invalid = np.abs(norms - 1.0) > QUATERNION_NORM_TOLERANCE

    if invalid.any():
        index = int(np.argmax(invalid))
        raise InputError(
            f"{path}: quaternion of pose {index} has norm {norms[index]:.4f}; "
            "expected unit quaternions in qx,qy,qz,qw order"
        )

    return quaternions_to_matrices(quaternions)
