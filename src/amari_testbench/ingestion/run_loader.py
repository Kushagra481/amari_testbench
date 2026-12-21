"""Assemble the files of one exported SLAM run into a single object."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import open3d as o3d
import pandas as pd

from ..config import ExperimentConfig, build_section, read_yaml_mapping
from ..errors import ConfigError, InputError
from .metrics_loader import InformationMatrices, load_frame_metrics, load_information_matrices
from .pointcloud_loader import load_point_cloud
from .trajectory_loader import Trajectory, load_trajectory

METADATA_FILE = "run.yaml"

# Logical input name -> accepted file names. Finding two of them is an error,
# since silently preferring one could evaluate a stale export.
INPUT_FILES: dict[str, tuple[str, ...]] = {
    "trajectory_gt": ("trajectory_gt.csv", "trajectory_gt.txt", "trajectory_gt.npy"),
    "trajectory_est": ("trajectory_est.csv", "trajectory_est.txt", "trajectory_est.npy"),
    "frame_metrics": ("metrics.csv", "metrics.npz"),
    "reconstruction": ("reconstruction.ply", "reconstruction.npy"),
    "gaussians": ("gaussians.ply", "gaussians.npy"),
    "ground_truth": ("ground_truth.ply", "ground_truth.npy"),
    "information": ("information.npz",),
}

RECONSTRUCTION_FRAMES = ("estimated_world", "ground_truth_world")


@dataclass
class InformationDeclaration:
    """What the exporter guarantees about its information values.

    These properties cannot be verified from the numbers, so nothing is assumed
    when they are left undeclared.
    """

    state_dim: int | None = None
    same_state: bool = False
    same_linearization_point: bool = False
    same_gauge: bool = False
    # Number of unconstrained directions: 0 when the gauge is fixed, for
    # example by a pose prior, and 6 for a gauge-free RGB-D SLAM problem.
    gauge_dim: int = 0

    def __post_init__(self) -> None:
        if self.state_dim is not None and (not isinstance(self.state_dim, int) or self.state_dim < 1):
            raise ConfigError("information.state_dim must be an integer >= 1")

        if not isinstance(self.gauge_dim, int) or self.gauge_dim < 0:
            raise ConfigError("information.gauge_dim must be an integer >= 0")


@dataclass
class RunMetadata:
    """Contents of run.yaml. Every field is optional."""

    experiment: dict[str, Any] = field(default_factory=dict)
    # Which world frame the reconstruction and Gaussian clouds are expressed in.
    reconstruction_frame: str | None = None
    # Wall-clock duration, needed for execution time and FPS.
    wall_time_s: float | None = None
    repetition: int | None = None
    seed: int | None = None
    # True for generated data, so it is never mistaken for a real result.
    synthetic: bool = False
    information: InformationDeclaration = field(default_factory=InformationDeclaration)

    def __post_init__(self) -> None:
        if self.reconstruction_frame not in (None, *RECONSTRUCTION_FRAMES):
            raise ConfigError(f"reconstruction_frame must be one of {RECONSTRUCTION_FRAMES}")

        wall = self.wall_time_s

        if wall is not None and not (isinstance(wall, (int, float)) and math.isfinite(wall) and wall > 0):
            raise ConfigError("wall_time_s must be a finite number > 0")


@dataclass
class RunData:
    """Raw measurements of one run. Missing optional inputs are None."""

    path: Path
    metadata: RunMetadata
    files: dict[str, Path]
    trajectory_gt: Trajectory | None = None
    trajectory_est: Trajectory | None = None
    frame_metrics: pd.DataFrame | None = None
    reconstruction: o3d.geometry.PointCloud | None = None
    gaussians: o3d.geometry.PointCloud | None = None
    ground_truth: o3d.geometry.PointCloud | None = None
    information: InformationMatrices | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        """Directory name, used to label the run."""
        return self.path.name


def is_run_directory(path: Path) -> bool:
    """Return whether a directory contains at least one recognised data file."""
    return path.is_dir() and bool(_find_files(path))


def load_run(path: Path) -> RunData:
    """Load every recognised file in a run directory.

    A missing file leaves its field as None. A file that exists but is
    malformed raises, because ignoring it would hide a broken exporter.
    """
    path = path.resolve()

    if not path.is_dir():
        raise InputError(f"{path}: run directory does not exist")

    files = _find_files(path)

    if not files:
        raise InputError(f"{path}: no recognised input files; see 'Export format' in README.md")

    run = RunData(path=path, metadata=_load_metadata(path / METADATA_FILE), files=files)

    for name in ("trajectory_gt", "trajectory_est"):
        if name in files:
            trajectory = load_trajectory(files[name])
            setattr(run, name, trajectory)
            run.warnings.extend(trajectory.warnings)

    if "frame_metrics" in files:
        run.frame_metrics, warnings = load_frame_metrics(files["frame_metrics"])
        run.warnings.extend(warnings)

    for name in ("reconstruction", "gaussians", "ground_truth"):
        if name in files:
            cloud, warnings = load_point_cloud(files[name])
            setattr(run, name, cloud)
            run.warnings.extend(warnings)

    if "information" in files:
        run.information = load_information_matrices(files["information"])

    return run


def resolve_experiment(
    defaults: ExperimentConfig, metadata: RunMetadata, overrides: dict[str, Any]
) -> ExperimentConfig:
    """Merge experiment metadata: overrides beat run.yaml, which beats defaults."""
    values = {item.name: getattr(defaults, item.name) for item in fields(ExperimentConfig)}
    values.update(metadata.experiment)
    values.update({key: value for key, value in overrides.items() if value is not None})
    return build_section(ExperimentConfig, values, "experiment metadata")


def file_sha256(path: Path) -> str:
    """Hash a file so that results can be traced to their exact inputs."""
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)

    return digest.hexdigest()


def _find_files(path: Path) -> dict[str, Path]:
    """Map logical input names to the files present in a run directory."""
    found: dict[str, Path] = {}

    for name, candidates in INPUT_FILES.items():
        existing = [path / candidate for candidate in candidates if (path / candidate).is_file()]

        if len(existing) > 1:
            raise InputError(f"{path}: ambiguous input, found {[item.name for item in existing]}")

        if existing:
            found[name] = existing[0]

    return found


def _load_metadata(path: Path) -> RunMetadata:
    """Read run.yaml, or return empty metadata when the file does not exist."""
    if not path.exists():
        return RunMetadata()

    raw = read_yaml_mapping(path)
    raw["experiment"] = raw.get("experiment") or {}

    if not isinstance(raw["experiment"], dict):
        raise ConfigError(f"{path}: 'experiment' must be a mapping")

    raw["information"] = build_section(
        InformationDeclaration, raw.get("information") or {}, f"{path}: information"
    )
    return build_section(RunMetadata, raw, str(path))
