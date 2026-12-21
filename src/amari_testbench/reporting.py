"""Write evaluation and comparison results to disk."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from .comparison import Comparison
from .config import TestbenchConfig
from .errors import InputError
from .evaluation import Evaluation
from .visualization.plots import save_comparison_plot, save_run_plots
from .visualization.rerun_logger import write_recording

SUMMARY_FILE = "summary.json"
RECORDING_FILE = "recording.rrd"

# Point clouds are not copied because of their size. Their SHA-256 is part of
# the summary, which is enough to verify which files were evaluated.
RAW_SUFFIXES = (".csv", ".txt", ".npz")


def result_directory(root: Path, evaluation: Evaluation) -> Path:
    """Return a stable, readable directory for this run's results."""
    parts = [evaluation.experiment.dataset, evaluation.experiment.sequence, evaluation.experiment.policy]
    parts = [str(part) for part in (*parts, evaluation.run.name) if part]
    name = "__".join(parts)

    # Dataset names come from users, so neutralize anything unsafe in a path.
    return root / "".join(character if character.isalnum() or character in "-_." else "-" for character in name)


def write_results(evaluation: Evaluation, config: TestbenchConfig, root: Path) -> Path:
    """Write all artifacts of a run, replacing those of an earlier evaluation.

    Layout::

        summary.json              metrics, unavailable metrics, provenance
        per_frame_metrics.csv     raw columns plus derived_* columns
        reconstruction.json       reconstruction results in isolation
        config.yaml               configuration as resolved for this run
        raw/                      untouched copies of the tabular inputs
        plots/                    static figures
        recording.rrd             Rerun recording
    """
    directory = result_directory(root, evaluation)
    summary = evaluation.summary()
    _prepare(directory, summary)

    _write_json(directory / SUMMARY_FILE, summary)
    _write_json(
        directory / "reconstruction.json",
        {
            "details": summary["reconstruction"],
            "metrics": _group(summary["metrics"], "reconstruction/"),
            "unavailable": _group(summary["unavailable"], "reconstruction/"),
        },
    )
    evaluation.per_frame.to_csv(directory / "per_frame_metrics.csv", index=False)

    resolved = asdict(config) | {"experiment": asdict(evaluation.experiment)}
    (directory / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    raw = directory / "raw"
    raw.mkdir()

    for path in evaluation.run.path.iterdir():
        if path.name == "run.yaml" or (path in evaluation.run.files.values() and path.suffix in RAW_SUFFIXES):
            shutil.copy2(path, raw / path.name)

    save_run_plots(evaluation, directory / "plots")

    if config.rerun.enabled:
        write_recording(evaluation, directory / RECORDING_FILE, config.rerun.max_points)

    return directory


def write_comparison(comparison: Comparison, directory: Path) -> Path:
    """Write per-run values, per-policy statistics and the overview figure."""
    directory.mkdir(parents=True, exist_ok=True)
    comparison.runs.to_csv(directory / "comparison_runs.csv", index=False)
    comparison.policies.to_csv(directory / "comparison_policies.csv", index=False)
    _write_json(
        directory / "comparison.json",
        {
            "synthetic": comparison.synthetic,
            "runs": comparison.runs["run"].tolist(),
            "warnings": comparison.warnings,
        },
    )
    save_comparison_plot(comparison, directory / "comparison.png")
    return directory


def _prepare(directory: Path, summary: dict[str, Any]) -> None:
    """Clear earlier output of the same run, and refuse to replace another run's."""
    previous = directory / SUMMARY_FILE

    if previous.exists():
        source = json.loads(previous.read_text(encoding="utf-8")).get("input_dir")

        if source != summary["input_dir"]:
            raise InputError(
                f"{directory} already holds results for a different input ({source}); "
                "rename the run directory or choose another --output"
            )

    directory.mkdir(parents=True, exist_ok=True)

    # Remove only what this tool writes, so notes added by the user survive.
    for name in ("raw", "plots"):
        shutil.rmtree(directory / name, ignore_errors=True)

    (directory / RECORDING_FILE).unlink(missing_ok=True)


def _group(values: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {name: value for name, value in values.items() if name.startswith(prefix)}


def _write_json(path: Path, content: dict[str, Any]) -> None:
    # allow_nan=False: bare NaN is not valid JSON, and none should get this far.
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
