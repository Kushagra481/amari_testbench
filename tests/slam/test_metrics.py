"""Metric calculations on inputs with known results."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amari.evaluation import depth_error, performance, reprojection_statistics, tracking_statistics
from amari.tracking import series_statistics


def test_losses_and_recoveries_count_events_not_frames():
    status = pd.Series(["initialized", "tracked", "predicted", "predicted", "tracked", "predicted"])
    assert tracking_statistics(status) == {"tracked_fraction": 0.5, "losses": 2, "recoveries": 1}
    assert tracking_statistics(status[:2]) == {"tracked_fraction": 1.0, "losses": 0, "recoveries": 0}


def test_reprojection_statistics():
    result = reprojection_statistics(np.array([0.0, 0.0, 3.0, 4.0], np.float32))
    assert result["rmse_px"] == pytest.approx(2.5)
    assert result["mean_px"] == pytest.approx(1.75) and result["median_px"] == pytest.approx(1.5)
    assert np.isnan(reprojection_statistics(np.empty(0))["rmse_px"])


def test_depth_error_uses_the_trajectory_scale_and_only_comparable_pixels():
    sensor = np.full((4, 4), 2.0, np.float32)
    sensor[0, 0] = 0  # No measurement
    sensor[0, 1] = 9  # Out of range
    depth, alpha = np.full((4, 4), 4.2), np.ones((4, 4))
    depth[3, 3], alpha[3, 3] = 100, 0.1  # Not covered by the map
    rmse, coverage = depth_error(depth, alpha, sensor, scale=0.5)
    assert rmse == pytest.approx(0.1) and coverage == pytest.approx(13 / 14)


def test_depth_error_without_measurements():
    ones = np.ones((2, 2))
    assert np.isnan(depth_error(ones, ones, None, 1.0)).all()
    assert np.isnan(depth_error(ones, 0 * ones, ones, 1.0)[0]) and depth_error(ones, 0 * ones, ones, 1.0)[1] == 0


def test_end_to_end_time_is_the_sum_of_the_passes():
    result = performance(600, 100.0, 200.0)
    assert result["end_to_end_time_s"] == 300 and result["end_to_end_offline_fps"] == 2
    assert result["frontend_offline_fps"] == 6 and result["backend_offline_fps"] == 3
    assert set(performance(600, 100.0)) == {"frontend_time_s", "frontend_offline_fps"}


def test_series_statistics_skip_gaps_and_identifiers():
    table = pd.DataFrame({"frame_id": [0, 1, 2], "a_ms": [1.0, np.nan, 3.0], "empty": [np.nan] * 3})
    assert series_statistics(table) == {"a_ms_mean": 2.0, "a_ms_median": 2.0, "a_ms_p95": pytest.approx(2.9)}
