"""Point-cloud metrics for known geometric offsets."""

import numpy as np
import pytest

from amari_testbench.config import ReconstructionConfig
from amari_testbench.geometry import make_transform, rotation_from_vector, transform_points
from amari_testbench.ingestion.pointcloud_loader import make_point_cloud
from amari_testbench.metrics.reconstruction import PLANE_METRIC, evaluate_reconstruction, nearest_neighbors

# Downsampling is off so that distances stay exact.
CONFIG = ReconstructionConfig(f_score_thresholds_m=[0.02, 0.05], voxel_size_m=None)
IDENTITY = np.eye(4)


@pytest.fixture
def plane() -> np.ndarray:
    """A 1 m x 1 m grid in the xy plane with 10 cm spacing."""
    x, y = np.meshgrid(np.arange(11) / 10, np.arange(11) / 10)
    return np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)


@pytest.fixture
def plane_cloud(plane):
    return make_point_cloud(plane, np.tile([0.0, 0.0, 1.0], (len(plane), 1)))


def test_identical_clouds_are_perfect(plane, plane_cloud):
    values = evaluate_reconstruction(make_point_cloud(plane), plane_cloud, IDENTITY, CONFIG).metrics.values

    assert values["reconstruction/chamfer_m"] == 0
    assert values["reconstruction/f_score_at_20mm"] == 1


def test_offset_along_the_normal(plane, plane_cloud):
    shifted = make_point_cloud(plane + [0, 0, 0.03])
    values = evaluate_reconstruction(shifted, plane_cloud, IDENTITY, CONFIG).metrics.values

    for name in ("chamfer_m", "accuracy_mean_m", "completeness_mean_m", "point_to_point_rmse_m"):
        assert values[f"reconstruction/{name}"] == pytest.approx(0.03), name

    assert values[PLANE_METRIC] == pytest.approx(0.03)
    # 3 cm lies between the two thresholds.
    assert values["reconstruction/f_score_at_20mm"] == 0
    assert values["reconstruction/f_score_at_50mm"] == 1


def test_offset_within_the_plane_has_no_point_to_plane_error(plane, plane_cloud):
    shifted = make_point_cloud(plane + [0.03, 0, 0])
    values = evaluate_reconstruction(shifted, plane_cloud, IDENTITY, CONFIG).metrics.values

    assert values["reconstruction/point_to_point_rmse_m"] == pytest.approx(0.03)
    assert values[PLANE_METRIC] == pytest.approx(0.0, abs=1e-9)


def test_missing_geometry_lowers_recall_but_not_precision(plane, plane_cloud):
    half = make_point_cloud(plane[plane[:, 0] < 0.45])  # 5 of 11 columns
    values = evaluate_reconstruction(half, plane_cloud, IDENTITY, CONFIG).metrics.values
    recall = 5 / 11

    assert values["reconstruction/precision_at_20mm"] == 1
    assert values["reconstruction/recall_at_20mm"] == pytest.approx(recall)
    assert values["reconstruction/f_score_at_20mm"] == pytest.approx(2 * recall / (1 + recall))


def test_supplied_frame_transform_is_applied(plane, plane_cloud):
    t_est_gt = make_transform(rotation_from_vector(np.array([0.5, 1.0, -0.3])), np.array([3.0, 0, -2]))
    exported = make_point_cloud(transform_points(t_est_gt, plane))
    values = evaluate_reconstruction(exported, plane_cloud, np.linalg.inv(t_est_gt), CONFIG).metrics.values

    assert values["reconstruction/chamfer_m"] == pytest.approx(0, abs=1e-9)
    # The caller's cloud must not have been moved.
    np.testing.assert_allclose(np.asarray(exported.points), transform_points(t_est_gt, plane))


def test_point_to_plane_needs_ground_truth_normals(plane):
    metrics = evaluate_reconstruction(make_point_cloud(plane), make_point_cloud(plane), IDENTITY, CONFIG).metrics
    assert "no normals" in metrics.unavailable[PLANE_METRIC]


def test_icp_removes_a_small_misalignment(rng):
    points = rng.uniform(size=(3000, 3))
    offset = make_transform(rotation_from_vector(np.array([0, 0, 0.01])), np.array([0.01, -0.005, 0.008]))
    source, target = make_point_cloud(transform_points(offset, points)), make_point_cloud(points)

    plain = evaluate_reconstruction(source, target, IDENTITY, CONFIG)
    config = ReconstructionConfig(f_score_thresholds_m=[0.02], voxel_size_m=None, registration="icp")
    refined = evaluate_reconstruction(source, target, IDENTITY, config)

    assert plain.metrics.values["reconstruction/chamfer_m"] > 0.005
    assert refined.metrics.values["reconstruction/chamfer_m"] < 1e-4
    np.testing.assert_allclose(refined.t_gt_reconstruction, np.linalg.inv(offset), atol=1e-3)
    assert any("ICP" in text for text in refined.metrics.warnings)


def test_failed_icp_yields_no_metrics(plane, plane_cloud):
    config = ReconstructionConfig(registration="icp", voxel_size_m=None)
    metrics = evaluate_reconstruction(make_point_cloud(plane + [0, 0, 5.0]), plane_cloud, IDENTITY, config).metrics

    assert metrics.values == {}
    assert "ICP fitness" in metrics.unavailable["reconstruction/chamfer_m"]


def test_nearest_neighbors_match_brute_force(rng):
    query, reference = rng.normal(size=(50, 3)), rng.normal(size=(80, 3))
    pairwise = np.linalg.norm(query[:, None] - reference[None], axis=2)
    distance, index = nearest_neighbors(query, reference)

    np.testing.assert_allclose(distance, pairwise.min(axis=1))
    np.testing.assert_array_equal(index, pairwise.argmin(axis=1))
