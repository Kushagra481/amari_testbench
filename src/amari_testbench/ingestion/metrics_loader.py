"""Load per-frame measurements and optional information matrices."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import InputError

REQUIRED_COLUMNS = ("frame", "timestamp")

# Physical quantities that can never be negative.
NON_NEGATIVE_COLUMNS = (
    "tracking_ms",
    "mapping_ms",
    "memory_ms",
    "active_gaussians",
    "archived_gaussians",
    "gpu_mem_mb",
    "cpu_archive_mb",
    "cpu_archive_raw_mb",
    "info_state_dim",
)

# Log-determinants may legitimately have either sign.
SIGNED_COLUMNS = ("info_logdet_before", "info_logdet_after")

KNOWN_COLUMNS = REQUIRED_COLUMNS + NON_NEGATIVE_COLUMNS + SIGNED_COLUMNS


@dataclass
class InformationMatrices:
    """Information matrices around K memory-management operations.

    ``before[k]`` and ``after[k]`` are full joint matrices over the same d-dim
    state. Whether they share a gauge and linearization point cannot be read
    off the numbers; the exporter must declare that in run.yaml.
    """

    timestamps: np.ndarray  # (K,) seconds
    before: np.ndarray  # (K, d, d)
    after: np.ndarray  # (K, d, d)


def load_frame_metrics(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load per-frame measurements from ``.csv`` or ``.npz``.

    Only ``frame`` and ``timestamp`` are required. An empty cell means "not
    measured in this frame" and is kept as NaN; it is never turned into zero.

    Returns:
        The validated table and a list of non-fatal warnings.
    """
    try:
        if path.suffix == ".csv":
            table = pd.read_csv(path, skipinitialspace=True)
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                table = pd.DataFrame({name: archive[name] for name in archive.files})
        else:
            raise InputError(f"{path}: unsupported metrics format '{path.suffix}'")
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        raise InputError(f"{path}: cannot parse metrics: {error}") from error

    missing = [name for name in REQUIRED_COLUMNS if name not in table]

    if missing:
        raise InputError(f"{path}: missing required column(s) {missing}")

    if table.empty:
        raise InputError(f"{path}: contains no frames")

    # Unknown columns stay in the raw artifact but are not interpreted. Warning
    # about them catches typos such as "gpu_memory_mb".
    unknown = [name for name in table if name not in KNOWN_COLUMNS]
    warnings = [f"{path.name}: ignoring unknown column(s) {unknown}"] if unknown else []
    table = table[[name for name in KNOWN_COLUMNS if name in table]]

    return _validate(table, path), warnings


def _validate(table: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Coerce to float and reject impossible values, naming the first bad row."""
    table = table.copy()

    for name in table:
        try:
            table[name] = pd.to_numeric(table[name]).astype(float)
        except (ValueError, TypeError) as error:
            raise InputError(f"{path}: column '{name}' is not numeric: {error}") from error

        if np.isinf(table[name]).any():
            raise InputError(f"{path}: column '{name}' contains infinite values")

        if name in NON_NEGATIVE_COLUMNS and (table[name] < 0).any():
            row = int((table[name] < 0).to_numpy().argmax())
            raise InputError(f"{path}: negative '{name}' in data row {row}")

    if table[list(REQUIRED_COLUMNS)].isna().any().any():
        raise InputError(f"{path}: 'frame' and 'timestamp' must be set in every row")

    for name in REQUIRED_COLUMNS:
        if (table[name].diff().iloc[1:] <= 0).any():
            raise InputError(f"{path}: '{name}' must be strictly increasing")

    if (table["frame"] % 1 != 0).any():
        raise InputError(f"{path}: 'frame' must contain integers")

    table["frame"] = table["frame"].astype(int)
    return table


def load_information_matrices(path: Path) -> InformationMatrices:
    """Load ``timestamps``, ``before`` and ``after`` arrays from an ``.npz`` file."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = [name for name in ("timestamps", "before", "after") if name not in archive.files]

            if missing:
                raise InputError(f"{path}: missing array(s) {missing}")

            result = InformationMatrices(
                archive["timestamps"].astype(float),
                archive["before"].astype(float),
                archive["after"].astype(float),
            )
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        raise InputError(f"{path}: cannot parse information matrices: {error}") from error

    shape = result.before.shape

    # Different shapes mean different state vectors, whose determinants live on
    # different scales. There is no meaningful way to compare them.
    if len(shape) != 3 or shape[1] != shape[2] or shape != result.after.shape:
        raise InputError(
            f"{path}: 'before' and 'after' must both have shape (K, d, d); "
            f"got {shape} and {result.after.shape}"
        )

    if shape[0] == 0 or shape[1] == 0 or result.timestamps.shape != (shape[0],):
        raise InputError(f"{path}: need at least one non-empty matrix and one timestamp per matrix")

    if not all(np.isfinite(array).all() for array in (result.timestamps, result.before, result.after)):
        raise InputError(f"{path}: arrays must be finite")

    if np.any(np.diff(result.timestamps) <= 0):
        raise InputError(f"{path}: 'timestamps' must be strictly increasing")

    return result
