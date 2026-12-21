"""Record evaluations in MLflow."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Reduces console noise; must be set before MLflow is imported.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
from mlflow.entities import Metric  # noqa: E402

from ..comparison import Comparison  # noqa: E402
from ..config import MlflowConfig  # noqa: E402
from ..errors import ConfigError  # noqa: E402
from ..evaluation import Evaluation  # noqa: E402

# Per-frame columns stored as stepped metrics, so MLflow can overlay runs.
SERIES = (
    "tracking_ms",
    "mapping_ms",
    "memory_ms",
    "active_gaussians",
    "archived_gaussians",
    "gpu_mem_mb",
    "cpu_archive_mb",
    "derived_translation_error_m",
    "derived_retention_ratio",
)

# Upper limit that MLflow accepts per log_batch call.
BATCH_SIZE = 1000

SQLITE_PREFIX = "sqlite:///"


class MlflowLogger:
    """Writes runs to one MLflow experiment."""

    def __init__(self, config: MlflowConfig, project_root: Path) -> None:
        mlflow.set_tracking_uri(resolve_tracking_uri(config.tracking_uri, project_root))
        experiment = mlflow.get_experiment_by_name(config.experiment_name)

        if experiment is None:
            # Pin the artifact location. Otherwise it would depend on the
            # directory from which the testbench happens to be started.
            location = (project_root / config.artifact_dir).resolve().as_uri()
            experiment_id = mlflow.create_experiment(config.experiment_name, artifact_location=location)
        elif experiment.lifecycle_stage != "active":
            raise ConfigError(f"MLflow experiment '{config.experiment_name}' is deleted; restore or rename it")
        else:
            experiment_id = experiment.experiment_id

        self._experiment_id = experiment_id

    def log_evaluation(self, evaluation: Evaluation, result_dir: Path) -> str:
        """Log parameters, metrics, series and artifacts. Returns the run id."""
        summary = evaluation.summary()
        tags = {
            "run_type": "evaluation",
            "policy": evaluation.experiment.policy,
            "dataset": evaluation.experiment.dataset or "unspecified",
            "sequence": evaluation.experiment.sequence or "unspecified",
            "synthetic": str(evaluation.run.metadata.synthetic).lower(),
            "evaluation_fingerprint": evaluation.config.fingerprint(),
            # Makes "not measured" visible in the UI, where the value is blank.
            "unavailable_metrics": ", ".join(sorted(evaluation.metrics.unavailable)) or "none",
        }

        with self._start_run(evaluation.run.name, tags) as run_id:
            mlflow.log_params(_parameters(summary))
            mlflow.log_metrics(evaluation.metrics.values)
            _log_series(run_id, evaluation)
            mlflow.log_artifacts(str(result_dir))

        return run_id

    def log_comparison(self, comparison: Comparison, result_dir: Path) -> str:
        """Log comparison tables and figure as a run of their own."""
        tags = {"run_type": "comparison", "synthetic": str(comparison.synthetic).lower()}

        with self._start_run("comparison", tags) as run_id:
            mlflow.log_param("compared_runs", ", ".join(comparison.runs["run"]))
            mlflow.log_artifacts(str(result_dir))

        return run_id

    @contextmanager
    def _start_run(self, name: str, tags: dict[str, str]) -> Iterator[str]:
        with mlflow.start_run(experiment_id=self._experiment_id, run_name=name, tags=tags) as run:
            yield run.info.run_id


def resolve_tracking_uri(uri: str, project_root: Path) -> str:
    """Anchor a relative SQLite path at the project root; keep other URIs as they are."""
    if not uri.startswith(SQLITE_PREFIX):
        return uri

    # Joining with an absolute path returns that path unchanged.
    return SQLITE_PREFIX + (project_root / uri.removeprefix(SQLITE_PREFIX)).resolve().as_posix()


def _parameters(summary: dict[str, Any]) -> dict[str, Any]:
    """Flatten experiment and evaluation settings. Unset values are logged as 'unset'."""
    experiment = dict(summary["experiment"])
    slam, compression = experiment.pop("slam"), experiment.pop("compression")

    parameters = {
        **experiment,
        **_flatten(compression, "compression"),
        **_flatten(slam, "slam"),
        **_flatten(summary["evaluation_config"], "evaluation"),
        "num_frames": summary["comparability"]["frame_count"],
        "repetition": summary["repetition"],
        "seed": summary["seed"],
        "baseline_runs": ", ".join(summary["baseline_runs"]) or None,
        "input_dir": summary["input_dir"],
    }

    if not compression:
        parameters["compression"] = None

    return {name: "unset" if value is None else value for name, value in parameters.items()}


def _flatten(values: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Turn nested mappings into dotted names, e.g. slam.tracking.iterations."""
    flat: dict[str, Any] = {}

    for key, value in values.items():
        name = f"{prefix}.{key}"
        flat.update(_flatten(value, name) if isinstance(value, dict) else {name: value})

    return flat


def _log_series(run_id: str, evaluation: Evaluation) -> None:
    """Upload per-frame values in batches; one call per value would take minutes."""
    table = evaluation.per_frame

    if "frame" not in table:
        return

    # MLflow wants wall-clock milliseconds. Sequence time is used instead so
    # that the "relative time" axis shows time within the sequence.
    milliseconds = (table["timestamp"] * 1000).round().astype("int64")
    metrics = [
        Metric(f"per_frame/{name}", float(value), int(time), int(frame))
        for name in SERIES
        if name in table
        for value, time, frame in zip(table[name], milliseconds, table["frame"])
        if value == value  # False only for NaN, meaning "not measured".
    ]
    client = mlflow.MlflowClient()

    for start in range(0, len(metrics), BATCH_SIZE):
        client.log_batch(run_id, metrics=metrics[start : start + BATCH_SIZE])
