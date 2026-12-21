"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from .comparison import Comparison, check_comparable, compare, load_summary
from .config import BASELINE_POLICY, POLICIES, ExperimentConfig, TestbenchConfig, load_config
from .errors import ConfigError, InputError, TestbenchError
from .evaluation import Baseline, comparability, evaluate_run
from .ingestion.run_loader import RunData, is_run_directory, load_run, resolve_experiment
from .metrics.memory import evaluate_memory
from .reporting import RECORDING_FILE, write_comparison, write_results

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Metrics shown in the terminal; the complete set is in summary.json.
HEADLINE_METRICS = {
    "tracking/ate_rmse_m": "ATE (m)",
    "reconstruction/chamfer_m": "Chamfer (m)",
    "memory/gpu_peak_mb": "GPU peak (MB)",
    "memory/gpu_peak_reduction_pct": "GPU saved (%)",
    "memory/total_peak_reduction_pct": "Total saved (%)",
    "runtime/fps": "FPS",
    "information/retention_ratio_mean": "Info kept",
}


def main(arguments: list[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    parser = _build_parser()
    options = parser.parse_args(arguments)

    if options.baseline and not options.input:
        parser.error("--baseline can only be used with --input")

    if options.policy and not options.input:
        parser.error("--policy can only be used with --input; suites read the policy from each run.yaml")

    try:
        _dispatch(options)
    except TestbenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_evaluation.py", description="Evaluate memory-management policies for Gaussian SLAM."
    )

    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--input", type=Path, metavar="RUN_DIR", help="evaluate one exported run")
    action.add_argument("--suite", type=Path, metavar="DIR", help="evaluate and compare every run in DIR")
    action.add_argument("--compare", type=Path, nargs="+", metavar="RESULT_DIR", help="compare evaluated runs")
    action.add_argument("--view", type=Path, nargs="+", metavar="RESULT_DIR", help="open results in Rerun")
    action.add_argument(
        "--generate-synthetic",
        type=Path,
        nargs="?",
        const=PROJECT_ROOT / "data" / "synthetic",
        metavar="DIR",
        help="write synthetic runs of every policy (default: data/synthetic)",
    )

    general = parser.add_argument_group("general")
    general.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "default.yaml")
    general.add_argument("--output", type=Path, help="result directory (default: output_dir from the config)")
    general.add_argument("--no-mlflow", action="store_true", help="do not create MLflow runs")
    general.add_argument("--no-rerun", action="store_true", help="do not write Rerun recordings")

    metadata = parser.add_argument_group("experiment metadata (overrides run.yaml and the config)")
    metadata.add_argument("--policy", choices=POLICIES)
    metadata.add_argument("--dataset")
    metadata.add_argument("--sequence")
    metadata.add_argument("--memory-budget-mb", type=float)
    metadata.add_argument("--pruning-threshold", type=float)
    metadata.add_argument("--merge-threshold", type=float)
    metadata.add_argument(
        "--baseline", type=Path, nargs="+", metavar="RUN_DIR", help="no_pruning runs that --input is compared with"
    )

    scoring = parser.add_argument_group("scoring (overrides the config)")
    scoring.add_argument("--max-time-difference-s", type=float)
    scoring.add_argument("--rpe-delta-frames", type=int)
    scoring.add_argument("--f-score-thresholds-m", type=float, nargs="+")
    scoring.add_argument("--registration", choices=("none", "icp"))

    synthetic = parser.add_argument_group("synthetic data")
    synthetic.add_argument("--repetitions", type=int, default=3, help="runs per policy (default: 3)")
    synthetic.add_argument("--seed", type=int, default=0)
    return parser


def _dispatch(options: argparse.Namespace) -> None:
    if options.view:
        _view(options.view)
        return

    if options.generate_synthetic:
        _generate(options)
        return

    config = _load_configuration(options)
    output = (options.output or PROJECT_ROOT / config.output_dir).resolve()

    if options.compare:
        _finish_comparison([load_summary(path) for path in options.compare], config, output)
    elif options.suite:
        if not options.suite.is_dir():
            raise InputError(f"{options.suite}: directory does not exist")

        paths = sorted(path for path in options.suite.iterdir() if is_run_directory(path))

        if len(paths) < 2:
            raise InputError(f"{options.suite}: expected at least two run directories, found {len(paths)}")

        _finish_comparison(_evaluate_all(paths, [], options, config, output), config, output)
    else:
        summary = _evaluate_all([options.input], options.baseline or [], options, config, output)[0]
        _print_summary(summary)


def _load_configuration(options: argparse.Namespace) -> TestbenchConfig:
    """Load the config file and apply command-line overrides."""
    config = load_config(options.config)
    trajectory, reconstruction = config.evaluation.trajectory, config.evaluation.reconstruction

    overrides = (
        (trajectory, "max_time_difference_s", options.max_time_difference_s),
        (trajectory, "rpe_delta_frames", options.rpe_delta_frames),
        (reconstruction, "f_score_thresholds_m", options.f_score_thresholds_m),
        (reconstruction, "registration", options.registration),
    )

    for section, name, value in overrides:
        if value is not None:
            setattr(section, name, value)

    # Assignments bypass dataclass validation, so run it again.
    trajectory.__post_init__()
    reconstruction.__post_init__()

    config.mlflow.enabled = config.mlflow.enabled and not options.no_mlflow
    config.rerun.enabled = config.rerun.enabled and not options.no_rerun
    return config


def _evaluate_all(
    inputs: list[Path], baselines: list[Path], options: argparse.Namespace, config: TestbenchConfig, output: Path
) -> list[dict[str, Any]]:
    """Evaluate runs one after another, sharing one no-pruning baseline.

    A light first pass checks that all runs are comparable and collects baseline
    memory use. Problems therefore surface before anything is written, and only
    one run is held in memory at a time.
    """
    descriptors, baseline = {}, Baseline()

    for path in [*inputs, *baselines]:
        run = load_run(path)
        experiment = _resolve(run, options, config, is_baseline=path in baselines)
        descriptors[str(run.path)] = comparability(run, experiment, config.evaluation)

        if experiment.policy == BASELINE_POLICY:
            baseline.run_names.append(run.name)
            baseline.memory.append(evaluate_memory(run.frame_metrics).values)

    check_comparable(descriptors)
    logger = _create_mlflow_logger(config)
    summaries = []

    for path in inputs:
        run = load_run(path)
        print(f"evaluating {run.name} ...", flush=True)

        evaluation = evaluate_run(run, _resolve(run, options, config), config.evaluation, baseline)
        directory = write_results(evaluation, config, output)

        if logger is not None:
            logger.log_evaluation(evaluation, directory)

        summaries.append(evaluation.summary())
        print(f"  results: {directory}")

    return summaries


def _resolve(
    run: RunData, options: argparse.Namespace, config: TestbenchConfig, is_baseline: bool = False
) -> ExperimentConfig:
    """Determine the experiment metadata of a run and insist on a policy."""
    names = ("dataset", "sequence")

    # Policy settings given on the command line describe --input, not its baseline.
    if not is_baseline:
        names += ("policy", "memory_budget_mb", "pruning_threshold", "merge_threshold")

    experiment = resolve_experiment(
        config.experiment, run.metadata, {name: getattr(options, name) for name in names}
    )

    if is_baseline:
        if experiment.policy not in (None, BASELINE_POLICY):
            raise ConfigError(f"{run.path}: --baseline needs a {BASELINE_POLICY} run, got '{experiment.policy}'")

        experiment.policy = BASELINE_POLICY

    if experiment.policy is None:
        raise ConfigError(f"{run.path}: no policy given; use --policy or set experiment.policy in run.yaml")

    return experiment


def _create_mlflow_logger(config: TestbenchConfig) -> Any | None:
    if not config.mlflow.enabled:
        return None

    # Imported on demand: MLflow takes seconds to load and is optional.
    from .tracking.mlflow_logger import MlflowLogger

    return MlflowLogger(config.mlflow, PROJECT_ROOT)


def _finish_comparison(summaries: list[dict[str, Any]], config: TestbenchConfig, output: Path) -> None:
    """Compare, write, track and print."""
    comparison = compare(summaries)
    experiment = summaries[0]["experiment"]
    parts = [str(part) for part in (experiment["dataset"], experiment["sequence"]) if part]
    name = "__".join(["comparison", *parts])
    safe_name = "".join(character if character.isalnum() or character in "-_." else "-" for character in name)
    directory = write_comparison(comparison, output / safe_name)

    logger = _create_mlflow_logger(config)

    if logger is not None:
        logger.log_comparison(comparison, directory)

    _print_comparison(comparison)
    print(f"\ncomparison: {directory}")


def _print_summary(summary: dict[str, Any]) -> None:
    """Print all metrics of one run, including the missing ones and why."""
    width = max(map(len, [*summary["metrics"], *summary["unavailable"]]))
    print(f"\n{summary['run_name']} ({summary['experiment']['policy']})")

    for name, value in summary["metrics"].items():
        print(f"  {name:<{width}}  {value:.6g}")

    for name, reason in summary["unavailable"].items():
        print(f"  {name:<{width}}  unavailable: {reason}")

    for text in summary["warnings"]:
        print(f"  warning: {text}")


def _print_comparison(comparison: Comparison) -> None:
    """Print the mean and standard deviation of the headline metrics per policy."""
    rows: dict[str, dict[str, str]] = {}

    for item in comparison.policies.itertuples():
        if item.metric in HEADLINE_METRICS:
            spread = "" if pd.isna(item.std) else f" +/- {item.std:.2g}"
            rows.setdefault(str(item.policy), {})[HEADLINE_METRICS[item.metric]] = f"{item.mean:.4g}{spread}"

    columns = [label for label in HEADLINE_METRICS.values() if any(label in row for row in rows.values())]
    order = [policy for policy in POLICIES if policy in rows]
    table = pd.DataFrame.from_dict(rows, orient="index").reindex(index=order, columns=columns).fillna("n/a")

    note = " [SYNTHETIC DATA]" if comparison.synthetic else ""
    print(f"\nmean +/- sample std per policy{note}\n{table.to_string()}")

    for text in comparison.warnings:
        print(f"warning: {text}")


def _view(directories: list[Path]) -> None:
    from .visualization.rerun_logger import open_viewer

    recordings = [path if path.suffix == ".rrd" else path / RECORDING_FILE for path in directories]

    for recording in recordings:
        if not recording.is_file():
            raise InputError(f"{recording}: no Rerun recording; evaluate the run without --no-rerun")

    open_viewer(recordings)


def _generate(options: argparse.Namespace) -> None:
    from .synthetic_data import generate_suite

    if options.repetitions < 1:
        raise ConfigError("--repetitions must be >= 1")

    paths = generate_suite(options.generate_synthetic, repetitions=options.repetitions, seed=options.seed)
    print(f"wrote {len(paths)} synthetic runs to {options.generate_synthetic}")
    print(f'next: python run_evaluation.py --suite "{options.generate_synthetic}"')
