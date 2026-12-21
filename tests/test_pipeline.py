"""End-to-end behaviour: evaluation, comparison, artifacts and tracking."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from amari_testbench import cli
from amari_testbench.comparison import compare
from amari_testbench.config import EvaluationConfig, ExperimentConfig, MlflowConfig
from amari_testbench.errors import ComparisonError
from amari_testbench.evaluation import evaluate_run
from amari_testbench.ingestion.run_loader import load_run
from amari_testbench.synthetic_data import T_EST_GT


def evaluate(path, policy):
    experiment = ExperimentConfig(dataset="D", sequence="S", policy=policy)
    return evaluate_run(load_run(path), experiment, EvaluationConfig())


@pytest.fixture
def config_file(tmp_path):
    """A configuration whose outputs all stay inside the temporary directory."""
    content = {
        "mlflow": {
            "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
            "artifact_dir": str(tmp_path / "artifacts"),
        },
        "output_dir": str(tmp_path / "results"),
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def test_known_world_transform_is_recovered(synthetic_runs):
    evaluation = evaluate(synthetic_runs["no_pruning"], "no_pruning")

    # Drift is about 8 mm, so the match is close but not exact.
    np.testing.assert_allclose(evaluation.t_gt_map @ T_EST_GT, np.eye(4), atol=0.02)
    assert evaluation.metrics.unavailable.keys() == {
        # No budget, no archive and no baseline: exactly these must be missing.
        "memory/frames_over_budget_pct",
        "memory/archive_compression_ratio",
        "memory/gpu_peak_reduction_pct",
        "memory/gpu_mean_reduction_pct",
        "memory/total_peak_reduction_pct",
        "memory/active_gaussians_peak_reduction_pct",
    }


def test_evaluation_is_reproducible(synthetic_runs):
    first, second = (evaluate(synthetic_runs["fifo"], "fifo").summary() for _ in range(2))
    assert json.dumps(first) == json.dumps(second)


def test_metrics_only_run_still_evaluates(tmp_path):
    (tmp_path / "metrics.csv").write_text("frame,timestamp,gpu_mem_mb\n0,0,5\n1,1,7\n", encoding="utf-8")
    metrics = evaluate(tmp_path, "fifo").metrics

    assert metrics.values == {"memory/gpu_mean_mb": 6.0, "memory/gpu_peak_mb": 7.0}
    assert "tracking/ate_rmse_m" in metrics.unavailable
    assert "reconstruction/chamfer_m" in metrics.unavailable


def test_map_is_not_scored_when_its_frame_is_unknown(synthetic_runs, tmp_path):
    source = synthetic_runs["fifo"]

    for name in ("reconstruction.ply", "ground_truth.ply"):
        shutil.copy(source / name, tmp_path)

    metrics = evaluate(tmp_path, "fifo").metrics
    assert "estimated world frame" in metrics.unavailable["reconstruction/chamfer_m"]


def test_per_frame_table_keeps_raw_and_derived_values_apart(synthetic_runs):
    evaluation = evaluate(synthetic_runs["fifo"], "fifo")
    raw = pd.read_csv(synthetic_runs["fifo"] / "metrics.csv")

    np.testing.assert_allclose(evaluation.per_frame["gpu_mem_mb"], raw["gpu_mem_mb"])
    assert evaluation.per_frame["derived_translation_error_m"].notna().all()


def test_comparison_aggregates_and_computes_reductions(synthetic_runs):
    summaries = [evaluate(path, policy).summary() for policy, path in synthetic_runs.items()]
    comparison = compare(summaries)
    peak = {item["run_name"]: item["metrics"]["memory/gpu_peak_mb"] for item in summaries}
    row = comparison.runs.set_index("run").loc["fifo"]

    assert row["memory/gpu_peak_reduction_pct"] == pytest.approx(100 * (1 - peak["fifo"] / peak["no_pruning"]))
    assert comparison.policies["n"].max() == 1
    # A single run has no measurable variability, so std must not be 0.
    assert comparison.policies["std"].isna().all()
    assert any("variability" in text for text in comparison.warnings)


@pytest.mark.parametrize("key", ["sequence", "evaluation_fingerprint", "ground_truth_trajectory_sha256", "frame_count"])
def test_unfair_comparisons_are_refused(synthetic_runs, key):
    summaries = [evaluate(synthetic_runs[policy], policy).summary() for policy in ("no_pruning", "fifo")]
    summaries[1]["comparability"][key] = "different"

    with pytest.raises(ComparisonError, match=key):
        compare(summaries)


def test_cli_suite_writes_all_artifacts_and_mlflow_runs(synthetic_runs, config_file, tmp_path):
    suite = next(iter(synthetic_runs.values())).parent
    assert cli.main(["--suite", str(suite), "--config", str(config_file)]) == 0

    result = tmp_path / "results" / "SYNTHETIC__room_loop__information_aware__information_aware"

    for name in (
        "summary.json",
        "per_frame_metrics.csv",
        "reconstruction.json",
        "config.yaml",
        "recording.rrd",
        "raw/metrics.csv",
        "raw/trajectory_est.csv",
        "plots/trajectory.png",
        "plots/memory.png",
    ):
        assert (result / name).stat().st_size > 0, name

    assert (tmp_path / "results" / "comparison__SYNTHETIC__room_loop" / "comparison.png").exists()

    import mlflow

    from amari_testbench.tracking.mlflow_logger import MlflowLogger

    # Opening the logger again must reuse the existing experiment.
    MlflowLogger(MlflowConfig(tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"), tmp_path)
    runs = mlflow.search_runs(experiment_names=["amari-slam-memory"])
    evaluated = runs[runs["tags.run_type"] == "evaluation"].set_index("tags.policy")

    assert set(evaluated.index) == set(synthetic_runs)
    assert (runs["tags.run_type"] == "comparison").sum() == 1
    assert evaluated.loc["fifo", "params.memory_budget_mb"] == "700.0"

    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    logged = evaluated.loc["information_aware", "metrics.tracking/ate_rmse_m"]
    assert logged == pytest.approx(summary["metrics"]["tracking/ate_rmse_m"])

    history = mlflow.MlflowClient().get_metric_history(evaluated.loc["fifo", "run_id"], "per_frame/gpu_mem_mb")
    assert len(history) == 40


def test_cli_reports_user_errors_without_a_traceback(tmp_path, capsys):
    assert cli.main(["--input", str(tmp_path / "nowhere"), "--no-mlflow"]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_cli_requires_a_policy(tmp_path, capsys):
    (tmp_path / "metrics.csv").write_text("frame,timestamp\n0,0\n", encoding="utf-8")

    assert cli.main(["--input", str(tmp_path), "--no-mlflow"]) == 1
    assert "no policy given" in capsys.readouterr().err
