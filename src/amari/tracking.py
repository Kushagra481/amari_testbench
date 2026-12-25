"""MLflow tracking of pipeline runs.

One MLflow run is written per evaluated pipeline run. It holds the settings, the
final metrics, one curve per per-frame measurement, the dataset, and the files
needed to inspect the result. The database lives next to the stored runs, in
``<runs_dir>/mlflow.db``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

# MLflow otherwise contacts its telemetry endpoint. Must be set before the import.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pandas as pd

from .config import AmariConfig, DatasetConfig
from .dataset import TumSequence
from .evaluation import position_errors
from .records import RecordReader

# Increase when the logged content changes, so that stored runs are logged again.
LAYOUT_VERSION = 2
IDENTITY_TAG = "amari.identity"

# Upper limit that MLflow accepts per log_batch call.
BATCH_SIZE = 1000
SAMPLE_VIEWS = 6

# Timeline columns that identify a frame instead of measuring something.
NOT_MEASURED = ("frame_id", "timestamp", "status")

DATASET_URL = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset"


def database_uri(config: AmariConfig) -> str:
    """Address of the MLflow database that belongs to a configuration."""
    return f"sqlite:///{Path(config.runs_dir).expanduser() / 'mlflow.db'}"


def web_pages(config: AmariConfig, server: str) -> dict[str, str]:
    """Experiment name -> address of its run table.

    MLflow opens in its mode for language models by default. That one asks for
    traces and hides these runs, so the addresses select the other mode.
    """
    import mlflow

    experiments = mlflow.MlflowClient(database_uri(config)).search_experiments(filter_string="name LIKE 'amari_%'")
    return {
        experiment.name: f"{server}/#/experiments/{experiment.experiment_id}/runs?workflowType=machine_learning"
        for experiment in sorted(experiments, key=lambda experiment: int(experiment.experiment_id))
    }


def track(config: AmariConfig, experiment: str, label: str, frontend: Path, backend: Path | None = None) -> str:
    """Log one evaluated run and return its MLflow run id.

    Stored runs are reused between invocations. Logging the same one twice would
    only create duplicates, so the existing MLflow run is returned instead.
    """
    import mlflow
    from mlflow.entities import RunStatus

    mlflow.set_tracking_uri(database_uri(config))
    client = mlflow.MlflowClient()
    experiment_id = _experiment(client, config, experiment)
    directories = [frontend] if backend is None else [frontend, backend]
    identity = _identity(label, directories)
    known = client.search_runs(
        [experiment_id], f"tags.`{IDENTITY_TAG}` = '{identity}' and attributes.status = 'FINISHED'", max_results=1
    )

    if known:
        return known[0].info.run_id

    manifests = [_read(directory / "manifest.json") for directory in directories]
    # Logging happens after the computation, and possibly much later. The run gets
    # the time at which it was computed, and the duration of its passes.
    end = int((directories[-1] / "manifest.json").stat().st_mtime * 1000)
    start = end - int(1000 * sum(manifest["wall_time_s"] for manifest in manifests))
    tags = {
        IDENTITY_TAG: identity,
        "dataset": "TUM RGB-D",
        "sequence": manifests[0]["sequence"],
        "condition": manifests[0]["condition"],
        "features": config.frontend.features,
        "policy": config.backend.mapping.policy if backend else "none",
        "frontend_dir": str(frontend),
        "backend_dir": str(backend or "none"),
    }
    run_id = client.create_run(experiment_id, start_time=start, tags=tags, run_name=label).info.run_id
    status = RunStatus.FAILED

    try:
        _log_content(client, run_id, config, manifests, frontend, backend)
        status = RunStatus.FINISHED
    finally:
        client.set_terminated(run_id, RunStatus.to_string(status), end_time=end)

    return run_id


def final_metrics(frontend: Path, backend: Path | None = None) -> dict[str, float]:
    """Flat metrics of an evaluated run, for example ``trajectory/ate_rmse_m``."""
    metrics = _read(frontend / "evaluation.json")

    if backend is not None:
        # The backend reports its own memory and runtime under the same names.
        kept = {name: metrics[name] for name in ("trajectory", "tracking")}
        metrics = {**kept, **_read(backend / "evaluation.json")}

    return _flatten(metrics)


def per_frame_series(frontend: Path, backend: Path | None = None) -> pd.DataFrame:
    """Everything measured per frame. Missing measurements are NaN."""
    records = RecordReader(frontend)
    table = pd.DataFrame(records.frames)
    table = table.drop(columns=[name for name in table if name not in NOT_MEASURED and not _is_number(table[name])])
    table["tracking_lost"] = pd.DataFrame(records.frames)["status"] == "predicted"

    if backend is not None:
        timeline = pd.read_csv(backend / "timeline.csv")
        # The frontend timings are more detailed than their sum in the timeline.
        extra = [name for name in timeline if name not in table and name != "status" and _is_number(timeline[name])]
        table = table.merge(timeline[["frame_id", *extra]], on="frame_id", how="left")

    sequence = TumSequence(DatasetConfig(**records.manifest["config"]["dataset"]))
    transform = np.array(_read(frontend / "evaluation.json")["trajectory"]["reference_from_map"])
    positions = np.array([arrays["pose"][:3, 3] for _, arrays in records])
    table["position_error_m"] = position_errors(sequence, table["timestamp"].to_numpy(), positions, transform)
    return table


def _log_content(client, run_id: str, config: AmariConfig, manifests: list, frontend: Path, backend: Path | None) -> None:
    from mlflow.entities import DatasetInput, InputTag, Metric, Param

    models = manifests[0]["models"]
    params = {
        **_text_leaves(asdict(config)),
        "sequence": manifests[0]["sequence"],
        "frontend_run": frontend.name,
        "moe_sha256": models["moe_sha256"] or "none",
        "depth_revision": models["depth_revision"] or "unknown",
    }
    client.log_batch(run_id, params=[Param(key, value) for key, value in params.items()])
    client.log_inputs(run_id, [DatasetInput(_dataset(manifests[0]), [InputTag("mlflow.data.context", "evaluation")])])

    table = per_frame_series(frontend, backend)
    # Sequence time, so that the "relative time" axis shows time in the recording.
    milliseconds = (table["timestamp"] * 1000).round().astype("int64")
    # MLflow rejects NaN and infinity in its SQL store; a gap says the same.
    metrics = [
        Metric(name, value, int(milliseconds.iloc[-1]), 0)
        for name, value in final_metrics(frontend, backend).items()
        if np.isfinite(value)
    ] + [
        Metric(f"per_frame/{name}", float(value), int(time), int(frame))
        for name in table.columns
        if name not in NOT_MEASURED
        for value, time, frame in zip(table[name].astype(float), milliseconds, table["frame_id"])
        if np.isfinite(value)
    ]

    for first in range(0, len(metrics), BATCH_SIZE):
        client.log_batch(run_id, metrics=metrics[first : first + BATCH_SIZE])

    client.log_dict(run_id, asdict(config), "config.json")
    client.log_text(run_id, table.to_csv(index=False), "per_frame.csv")
    client.log_artifact(run_id, str(frontend / "evaluation.json"), "frontend")

    if backend is None:
        return

    for file in ("evaluation.json", "plans.json", "timeline.csv"):
        client.log_artifact(run_id, str(backend / file), "backend")

    # A few renders of withheld frames; the rest stays in the run directory.
    views = sorted((backend / "views").glob("*_final.png"))

    for index in np.unique(np.linspace(0, len(views) - 1, min(SAMPLE_VIEWS, len(views))).astype(int)):
        client.log_artifact(run_id, str(views[index]), "renders")


def _experiment(client, config: AmariConfig, name: str) -> str:
    existing = client.get_experiment_by_name(name)

    if existing is None:
        location = (Path(config.runs_dir).expanduser().resolve() / "mlartifacts" / name).as_uri()
        experiment_id = client.create_experiment(name, artifact_location=location)
    else:
        experiment_id = existing.experiment_id

    return experiment_id


def _dataset(manifest: dict[str, Any]):
    from mlflow.entities import Dataset

    settings = manifest["config"]["dataset"]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    return Dataset(
        name=f"TUM RGB-D {manifest['sequence']} ({manifest['condition']})",
        digest=digest,
        source_type="http",
        source=json.dumps({"url": DATASET_URL}),
    )


def _identity(label: str, directories: list[Path]) -> str:
    """Changes when a run is recomputed or evaluated differently."""
    digest = hashlib.sha256(f"{LAYOUT_VERSION}:{label}".encode())

    for directory in directories:
        for file in ("manifest.json", "evaluation.json"):
            digest.update((directory / file).read_bytes())

    return digest.hexdigest()[:16]


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_number(column: pd.Series) -> bool:
    # Includes booleans, which become 0 and 1.
    return pd.api.types.is_numeric_dtype(column)


def _flatten(values: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}

    for key, value in values.items():
        name = f"{prefix}{key}"

        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}/"))
        elif isinstance(value, (int, float)):
            flat[name] = float(value)

    return flat


def _text_leaves(values: dict[str, Any], prefix: str = "") -> dict[str, str]:
    leaves: dict[str, str] = {}

    for key, value in values.items():
        name = f"{prefix}{key}"
        leaves.update(_text_leaves(value, f"{name}.") if isinstance(value, dict) else {name: str(value)})

    return leaves
