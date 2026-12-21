"""Memory and runtime statistics."""

import numpy as np
import pandas as pd
import pytest

from amari_testbench.metrics.memory import COMPRESSION_RATIO, compare_to_baseline, evaluate_memory
from amari_testbench.metrics.performance import evaluate_performance


@pytest.fixture
def table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame": range(4),
            "timestamp": [0.0, 0.1, 0.2, 0.3],
            "tracking_ms": [10.0, 20.0, 30.0, 40.0],
            "mapping_ms": [100.0, np.nan, np.nan, 200.0],
            "memory_ms": [1.0, 1.0, 1.0, 1.0],
            "active_gaussians": [100.0, 200.0, 300.0, 200.0],
            "archived_gaussians": [0.0, 0.0, 50.0, 150.0],
            "gpu_mem_mb": [500.0, 900.0, 700.0, 600.0],
            "cpu_archive_mb": [0.0, 0.0, 5.0, 350.0],
            "cpu_archive_raw_mb": [0.0, 0.0, 50.0, 1050.0],
        }
    )


def test_memory_statistics(table):
    values = evaluate_memory(table, budget_mb=650.0).values

    assert values["memory/active_gaussians_mean"] == 200
    assert values["memory/active_gaussians_peak"] == 300
    assert values["memory/archived_gaussians_mean"] == 50
    assert values["memory/gpu_mean_mb"] == 675
    assert values["memory/gpu_peak_mb"] == 900
    assert values["memory/cpu_archive_peak_mb"] == 350
    assert values["memory/frames_over_budget_pct"] == 50


def test_total_peak_is_the_peak_of_the_sum(table):
    # The peaks are 900 and 350 MB, but in different frames: 600 + 350 = 950.
    assert evaluate_memory(table).values["memory/total_peak_mb"] == 950


def test_compression_ratio_uses_the_final_archive(table):
    assert evaluate_memory(table).values[COMPRESSION_RATIO] == 3.0


def test_compression_ratio_of_unused_archive_is_unavailable(table):
    table["cpu_archive_mb"] = table["cpu_archive_raw_mb"] = 0.0
    assert "never used" in evaluate_memory(table).unavailable[COMPRESSION_RATIO]


def test_reduction_is_relative_to_the_mean_baseline():
    baselines = [{"memory/gpu_peak_mb": 900.0}, {"memory/gpu_peak_mb": 1100.0}]
    result = compare_to_baseline({"memory/gpu_peak_mb": 250.0}, baselines)

    assert result.values["memory/gpu_peak_reduction_pct"] == 75.0
    assert "memory/total_peak_reduction_pct" in result.unavailable


def test_reduction_without_baseline_is_unavailable():
    assert compare_to_baseline({"memory/gpu_peak_mb": 250.0}, []).values == {}


def test_missing_columns_only_affect_their_own_metrics(table):
    metrics = evaluate_memory(table[["frame", "timestamp", "gpu_mem_mb"]])

    assert metrics.values["memory/gpu_peak_mb"] == 900
    assert "memory/active_gaussians_mean" in metrics.unavailable
    assert "memory/total_peak_mb" in metrics.unavailable


def test_no_table_marks_everything_unavailable():
    assert evaluate_memory(None).values == {}
    assert evaluate_performance(None).values == {}


def test_latency_means_ignore_frames_without_the_stage(table):
    values = evaluate_performance(table, wall_time_s=0.5).values

    assert values["runtime/mapping_mean_ms"] == 150
    assert values["runtime/tracking_mean_ms"] == 25
    assert values["runtime/tracking_p95_ms"] == pytest.approx(38.5)
    assert values["runtime/stage_time_sum_s"] == pytest.approx(0.404)
    assert values["runtime/fps"] == 8


def test_fps_is_not_guessed_from_latencies(table):
    metrics = evaluate_performance(table)
    assert "runtime/fps" in metrics.unavailable
    assert "runtime/total_execution_s" in metrics.unavailable
