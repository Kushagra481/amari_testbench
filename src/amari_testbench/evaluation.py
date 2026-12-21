"""Turn the raw data of one run into metrics.

This module only computes. Writing files, plotting and experiment tracking
live elsewhere, so an evaluation can also be used directly from a notebook.
"""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .config import EvaluationConfig, ExperimentConfig
from .ingestion.run_loader import RunData, file_sha256
from .metrics.information import InformationResult, evaluate_information
from .metrics.memory import compare_to_baseline, evaluate_memory
from .metrics.performance import evaluate_performance
from .metrics.reconstruction import ReconstructionResult, evaluate_reconstruction, metric_names
from .metrics.result import MetricSet
from .metrics.trajectory import TrajectoryResult, associate, evaluate_trajectory

# Increase when the layout of summary.json changes incompatibly.
SCHEMA_VERSION = 1

# Libraries whose version can influence a metric value.
NUMERIC_PACKAGES = ("numpy", "pandas", "open3d")


@dataclass
class Baseline:
    """Memory metrics of the no-pruning runs that a run is compared against."""

    run_names: list[str] = field(default_factory=list)
    memory: list[dict[str, float]] = field(default_factory=list)


@dataclass
class Evaluation:
    """Everything derived from one run, next to the raw data it came from."""

    run: RunData
    experiment: ExperimentConfig
    config: EvaluationConfig
    metrics: MetricSet
    trajectory: TrajectoryResult
    information: InformationResult
    reconstruction: ReconstructionResult
    # Takes exported map coordinates to the ground-truth frame; None if unknown.
    t_gt_map: np.ndarray | None
    per_frame: pd.DataFrame
    baseline: Baseline

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable record of the evaluation."""
        t_gt_est = self.trajectory.t_gt_est

        return {
            "schema_version": SCHEMA_VERSION,
            "run_name": self.run.name,
            "input_dir": str(self.run.path),
            "synthetic": self.run.metadata.synthetic,
            "experiment": asdict(self.experiment),
            "repetition": self.run.metadata.repetition,
            "seed": self.run.metadata.seed,
            "comparability": comparability(self.run, self.experiment, self.config),
            "baseline_runs": self.baseline.run_names,
            "metrics": dict(sorted(self.metrics.values.items())),
            "unavailable": dict(sorted(self.metrics.unavailable.items())),
            "warnings": self.metrics.warnings,
            "alignment": {
                "t_gt_est": None if t_gt_est is None else t_gt_est.tolist(),
                "rotation_observable": self.trajectory.rotation_observable,
            },
            "reconstruction": self.reconstruction.details,
            "evaluation_config": asdict(self.config),
            "provenance": {
                "testbench_version": __version__,
                "python": platform.python_version(),
                "packages": {name: version(name) for name in NUMERIC_PACKAGES},
                "input_sha256": {name: file_sha256(path) for name, path in self.run.files.items()},
            },
        }


def evaluate_run(
    run: RunData,
    experiment: ExperimentConfig,
    config: EvaluationConfig,
    baseline: Baseline | None = None,
) -> Evaluation:
    """Compute all metrics that the exported data supports.

    Metric groups are independent: missing inputs for one never affect another.
    """
    baseline = baseline or Baseline()
    metrics = MetricSet(warnings=list(run.warnings))

    trajectory = evaluate_trajectory(run.trajectory_est, run.trajectory_gt, config.trajectory)
    metrics.merge(trajectory.metrics)

    memory = evaluate_memory(run.frame_metrics, experiment.memory_budget_mb)
    metrics.merge(memory)
    metrics.merge(compare_to_baseline(memory.values, baseline.memory))
    metrics.merge(evaluate_performance(run.frame_metrics, run.metadata.wall_time_s))

    information = evaluate_information(run.information, run.frame_metrics, run.metadata.information)
    metrics.merge(information.metrics)

    t_gt_map, frame_problem = _map_transform(run, trajectory, metrics)
    reconstruction = _evaluate_map(run, t_gt_map, frame_problem, config)
    metrics.merge(reconstruction.metrics)

    return Evaluation(
        run=run,
        experiment=experiment,
        config=config,
        metrics=metrics,
        trajectory=trajectory,
        information=information,
        reconstruction=reconstruction,
        t_gt_map=t_gt_map,
        per_frame=_build_per_frame(run, trajectory, information, config),
        baseline=baseline,
    )


def comparability(run: RunData, experiment: ExperimentConfig, config: EvaluationConfig) -> dict[str, Any]:
    """Return the properties that must match for two runs to be compared fairly."""

    def input_hash(name: str) -> str | None:
        return file_sha256(run.files[name]) if name in run.files else None

    frames = run.frame_metrics if run.frame_metrics is not None else run.trajectory_est

    return {
        "dataset": experiment.dataset,
        "sequence": experiment.sequence,
        "evaluation_fingerprint": config.fingerprint(),
        "frame_count": None if frames is None else len(frames),
        "ground_truth_trajectory_sha256": input_hash("trajectory_gt"),
        "ground_truth_cloud_sha256": input_hash("ground_truth"),
    }


def _map_transform(
    run: RunData, trajectory: TrajectoryResult, metrics: MetricSet
) -> tuple[np.ndarray | None, str]:
    """Find the transform from the map's frame to ground truth, or say why there is none."""
    frame = run.metadata.reconstruction_frame
    has_map = run.reconstruction is not None or run.gaussians is not None

    if frame is None:
        frame = "estimated_world"

        if has_map:
            metrics.warnings.append(
                "run.yaml does not set 'reconstruction_frame'; assuming the map is in the estimated world frame"
            )

    if frame == "ground_truth_world":
        return np.eye(4), ""

    if trajectory.t_gt_est is None:
        return None, "the map is in the estimated world frame, but no trajectory alignment is available"

    # A rotation about the direction of travel would be arbitrary here, and an
    # arbitrary rotation of the map makes every distance meaningless.
    if not trajectory.rotation_observable:
        return None, "the trajectory is a straight line, so the map orientation is not observable"

    return trajectory.t_gt_est, ""


def _evaluate_map(
    run: RunData, t_gt_map: np.ndarray | None, frame_problem: str, config: EvaluationConfig
) -> ReconstructionResult:
    """Choose which cloud to score, and score it if a comparison is valid."""
    # Prefer the dedicated reconstruction; Gaussian centres need not lie on the
    # surface, so they are only a fallback.
    source = "reconstruction" if run.reconstruction is not None else "gaussians"
    cloud = getattr(run, source)

    if cloud is None:
        problem = "no reconstructed or Gaussian point cloud"
    elif run.ground_truth is None:
        problem = "no ground-truth point cloud"
    else:
        problem = frame_problem

    if problem:
        result = ReconstructionResult()
        names = metric_names(config.reconstruction.f_score_thresholds_m)
        result.metrics.mark_unavailable(names, problem)
        return result

    result = evaluate_reconstruction(cloud, run.ground_truth, t_gt_map, config.reconstruction)
    result.details["source"] = source
    return result


def _build_per_frame(
    run: RunData, trajectory: TrajectoryResult, information: InformationResult, config: EvaluationConfig
) -> pd.DataFrame:
    """Join raw per-frame values with derived ones, which carry a ``derived_`` prefix."""
    if run.frame_metrics is not None:
        table = run.frame_metrics.copy()
    elif len(trajectory.translation_errors_m):
        table = pd.DataFrame({"timestamp": trajectory.timestamps})
    else:
        return information.per_event.copy()

    def attach(name: str, timestamps: np.ndarray, values: np.ndarray) -> None:
        # Same one-to-one matching as for poses, so no value is ever repeated.
        source, target = associate(
            timestamps, table["timestamp"].to_numpy(), config.trajectory.max_time_difference_s
        )
        aligned = np.full(len(table), np.nan)
        aligned[target] = values[source]
        table[f"derived_{name}"] = aligned

    if len(trajectory.translation_errors_m):
        attach("translation_error_m", trajectory.timestamps, trajectory.translation_errors_m)

    if trajectory.rotation_errors_deg is not None:
        attach("rotation_error_deg", trajectory.timestamps, trajectory.rotation_errors_deg)

    if len(information.per_event):
        events = information.per_event
        timestamps = events["timestamp"].to_numpy()
        attach("logdet_change_nats", timestamps, events["logdet_change_nats"].to_numpy())
        attach("retention_ratio", timestamps, events["retention_ratio"].to_numpy())

    return table
