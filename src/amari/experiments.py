"""Baseline experiments: define variants, run both passes, evaluate, track.

Each suite changes one thing relative to the base configuration:

    frontend   ORB only, MoE only, both; for every weather condition
    mapping    flat map, hierarchical storage, pruning policies at equal budget
    planning   static map against an incrementally updated one
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

# MLflow otherwise contacts its telemetry endpoint. Must be set before the import.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import pandas as pd

from .backend.pipeline import run_backend
from .config import CONDITIONS, FEATURE_MODES, AmariConfig, load_amari_config
from .evaluation import evaluate_backend, evaluate_frontend
from .frontend.pipeline import run_frontend

SUITES = ("frontend", "mapping", "planning")

FLAT = "backend.mapping.storage=flat"
UNLIMITED = ["backend.mapping.policy=no_pruning", "backend.mapping.max_gaussians=null"]


def variants(suite: str) -> dict[str, list[str]]:
    """Label -> configuration overrides."""
    if suite == "frontend":
        return {
            f"{condition}/{features}": [f"dataset.condition={condition}", f"frontend.features={features}"]
            for condition in CONDITIONS
            for features in FEATURE_MODES
        }
    if suite == "mapping":
        return {
            "baseline_flat": [FLAT, *UNLIMITED],
            "hierarchical": UNLIMITED,
            "hierarchical_fifo": ["backend.mapping.policy=fifo"],
            "hierarchical_opacity": ["backend.mapping.policy=opacity"],
            "hierarchical_information": ["backend.mapping.policy=information_aware"],
        }
    if suite == "planning":
        return {f"{mode}_map": [f"backend.navigation.map_mode={mode}"] for mode in ("static", "incremental")}

    raise ValueError(f"unknown suite {suite!r}")


def run_suite(config_path: Path, suite: str, overrides: list[str], force: bool = False) -> pd.DataFrame:
    """Run all variants of a suite one after the other and write a table.

    Runs are never parallel: they would compete for the GPU and falsify each
    other's timings.
    """
    rows = []

    for label, changes in variants(suite).items():
        print(f"\n=== {suite}: {label}", flush=True)
        # Variant settings come last, so that user overrides cannot undo them.
        config = load_amari_config(config_path, [*overrides, *changes])
        rows.append({"variant": label, **run_variant(config, suite, label, force)})

    table = pd.DataFrame(rows)
    output = Path(config.runs_dir).expanduser() / "reports"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / f"{suite}.csv", index=False)
    return table


def run_variant(config: AmariConfig, suite: str, label: str, force: bool = False) -> dict[str, float]:
    """Run one configuration as far as the suite needs it, and return flat metrics."""
    frontend = run_frontend(config, force and suite == "frontend")
    metrics = _evaluated(frontend, lambda: evaluate_frontend(frontend))
    directories = [frontend]

    if suite != "frontend":
        backend = run_backend(config, frontend, label, force)
        metrics = {**_only_online_tracking(metrics), **_evaluated(backend, lambda: evaluate_backend(backend, frontend))}
        directories.append(backend)

    flat = _flatten(metrics)
    _track(config, suite, label, flat, directories)
    return flat


def _evaluated(directory: Path, evaluate) -> dict[str, Any]:
    """Reuse a stored evaluation. It is deleted with its run whenever that is redone."""
    path = directory / "evaluation.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else evaluate()


def _only_online_tracking(metrics: dict[str, Any]) -> dict[str, Any]:
    return {"trajectory": metrics["trajectory"]}


def _flatten(values: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}

    for key, value in values.items():
        name = f"{prefix}{key}"

        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}/"))
        elif isinstance(value, (int, float)):
            flat[name] = float(value)

    return flat


def _track(config: AmariConfig, suite: str, label: str, metrics: dict[str, float], directories: list[Path]) -> None:
    """Log one run to MLflow. The database lives next to the runs."""
    import mlflow

    root = Path(config.runs_dir).expanduser()
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    name = f"amari_{suite}"

    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(root / "mlartifacts" / name).as_uri())

    mlflow.set_experiment(name)
    manifest = json.loads((directories[0] / "manifest.json").read_text(encoding="utf-8"))

    with mlflow.start_run(run_name=label):
        mlflow.log_params(
            {
                **_text_leaves(asdict(config)),
                "sequence": manifest["sequence"],
                "frontend_run": directories[0].name,
                "moe_sha256": manifest["models"]["moe_sha256"] or "none",
                "depth_revision": manifest["models"]["depth_revision"] or "unknown",
            }
        )
        # MLflow rejects NaN in its SQL store; a missing metric says the same.
        mlflow.log_metrics({key: value for key, value in metrics.items() if value == value})
        mlflow.log_dict(asdict(config), "config.json")

        for directory in directories:
            for file in ("evaluation.json", "plans.json", "timeline.csv"):
                if (directory / file).is_file():
                    mlflow.log_artifact(str(directory / file), directory.parent.name)


def _text_leaves(values: dict[str, Any], prefix: str = "") -> dict[str, str]:
    leaves: dict[str, str] = {}

    for key, value in values.items():
        name = f"{prefix}{key}"
        leaves.update(_text_leaves(value, f"{name}.") if isinstance(value, dict) else {name: str(value)})

    return leaves
