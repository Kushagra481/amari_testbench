"""Typed configuration loaded from YAML.

Unknown keys are rejected: a misspelled threshold that silently falls back to
its default would corrupt an experiment without anybody noticing.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .errors import ConfigError

# Policy names are labels only; the testbench never implements a policy.
POLICIES = ("no_pruning", "fifo", "opacity", "geometry_based", "information_aware")
BASELINE_POLICY = "no_pruning"

T = TypeVar("T")


@dataclass
class ExperimentConfig:
    """Describes what was run. Recorded with the results, never used for scoring."""

    dataset: str | None = None
    sequence: str | None = None
    policy: str | None = None
    memory_budget_mb: float | None = None
    pruning_threshold: float | None = None
    merge_threshold: float | None = None
    compression: dict[str, Any] = field(default_factory=dict)
    slam: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.policy is not None and self.policy not in POLICIES:
            raise ConfigError(f"unknown policy '{self.policy}'; expected one of {', '.join(POLICIES)}")

        if self.memory_budget_mb is not None:
            _require_positive("memory_budget_mb", self.memory_budget_mb)


@dataclass
class TrajectoryConfig:
    """Pose association and RPE settings."""

    max_time_difference_s: float = 0.02
    rpe_delta_frames: int = 1

    def __post_init__(self) -> None:
        _require_positive("max_time_difference_s", self.max_time_difference_s)

        if not isinstance(self.rpe_delta_frames, int) or self.rpe_delta_frames < 1:
            raise ConfigError("rpe_delta_frames must be an integer >= 1")


@dataclass
class ReconstructionConfig:
    """Point-cloud comparison settings. All lengths are in metres."""

    f_score_thresholds_m: list[float] = field(default_factory=lambda: [0.02, 0.05, 0.10])
    voxel_size_m: float | None = 0.01
    registration: str = "none"
    icp_max_distance_m: float = 0.10
    icp_min_fitness: float = 0.50

    def __post_init__(self) -> None:
        if not isinstance(self.f_score_thresholds_m, list) or not self.f_score_thresholds_m:
            raise ConfigError("f_score_thresholds_m must be a non-empty list")

        for threshold in self.f_score_thresholds_m:
            _require_positive("f_score_thresholds_m", threshold)

        if self.voxel_size_m is not None:
            _require_positive("voxel_size_m", self.voxel_size_m)

        if self.registration not in ("none", "icp"):
            raise ConfigError("registration must be 'none' or 'icp'")

        _require_positive("icp_max_distance_m", self.icp_max_distance_m)

        if not 0.0 <= self.icp_min_fitness <= 1.0:
            raise ConfigError("icp_min_fitness must be between 0 and 1")


@dataclass
class EvaluationConfig:
    """Everything that influences a metric value."""

    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    reconstruction: ReconstructionConfig = field(default_factory=ReconstructionConfig)

    def fingerprint(self) -> str:
        """Return a short hash that is equal only for identical scoring settings."""
        canonical = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


@dataclass
class MlflowConfig:
    """Experiment-tracking destination."""

    enabled: bool = True
    experiment_name: str = "amari-slam-memory"
    tracking_uri: str = "sqlite:///mlflow.db"
    artifact_dir: str = "mlruns"


@dataclass
class RerunConfig:
    """Visualization settings; these never affect metrics."""

    enabled: bool = True
    max_points: int = 200_000


@dataclass
class TestbenchConfig:
    """Root configuration object."""

    __test__ = False  # Not a pytest class, despite the name.

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    mlflow: MlflowConfig = field(default_factory=MlflowConfig)
    rerun: RerunConfig = field(default_factory=RerunConfig)
    output_dir: str = "results"


def load_config(path: Path) -> TestbenchConfig:
    """Load and validate a YAML configuration file."""
    raw = read_yaml_mapping(path)
    _reject_unknown_keys(TestbenchConfig, raw, str(path))

    evaluation = _mapping(raw, "evaluation")
    _reject_unknown_keys(EvaluationConfig, evaluation, "evaluation")

    return TestbenchConfig(
        experiment=build_section(ExperimentConfig, _mapping(raw, "experiment"), "experiment"),
        evaluation=EvaluationConfig(
            trajectory=build_section(
                TrajectoryConfig, _mapping(evaluation, "trajectory"), "evaluation.trajectory"
            ),
            reconstruction=build_section(
                ReconstructionConfig, _mapping(evaluation, "reconstruction"), "evaluation.reconstruction"
            ),
        ),
        mlflow=build_section(MlflowConfig, _mapping(raw, "mlflow"), "mlflow"),
        rerun=build_section(RerunConfig, _mapping(raw, "rerun"), "rerun"),
        output_dir=str(raw.get("output_dir", "results")),
    )


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level must be a mapping."""
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"{path}: file not found") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: invalid YAML: {error}") from error

    if content is None:
        return {}

    if not isinstance(content, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")

    return content


def build_section(cls: type[T], values: Any, where: str) -> T:
    """Instantiate a config dataclass, rejecting unknown keys and wrong types."""
    if not isinstance(values, dict):
        raise ConfigError(f"{where}: expected a mapping")

    _reject_unknown_keys(cls, values, where)

    try:
        return cls(**values)
    except TypeError as error:
        raise ConfigError(f"{where}: {error}") from error


def _mapping(parent: dict[str, Any], key: str) -> dict[str, Any]:
    """Return a nested mapping, treating an absent or empty section as {}."""
    value = parent.get(key) or {}

    if not isinstance(value, dict):
        raise ConfigError(f"{key}: expected a mapping")

    return value


def _reject_unknown_keys(cls: type, values: dict[str, Any], where: str) -> None:
    allowed = {item.name for item in fields(cls)}
    unknown = sorted(str(key) for key in set(values) - allowed)

    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def _require_positive(name: str, value: Any) -> None:
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)

    # isfinite also rejects NaN, which a plain `value <= 0` check would accept.
    if not is_number or not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{name} must be a finite number > 0, got {value!r}")
