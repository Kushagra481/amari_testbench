"""Association, alignment, ATE and RPE against analytically known answers."""

import numpy as np
import pytest

from amari_testbench.config import TrajectoryConfig
from amari_testbench.geometry import (
    make_transform,
    matrices_to_quaternions,
    quaternions_to_matrices,
    rotation_angles_deg,
    rotation_from_vector,
    transform_points,
)
from amari_testbench.ingestion.trajectory_loader import Trajectory
from amari_testbench.metrics.trajectory import (
    ATE_METRICS,
    ROTATION_METRICS,
    RPE_METRICS,
    DegenerateTrajectoryError,
    align_rigid,
    associate,
    evaluate_trajectory,
)

CONFIG = TrajectoryConfig()
WORLD_CHANGE = make_transform(rotation_from_vector(np.array([0.4, -1.2, 2.0])), np.array([5.0, -3.0, 1.0]))


def moved(trajectory: Trajectory, transform: np.ndarray = WORLD_CHANGE) -> Trajectory:
    """Express a trajectory in another world frame."""
    return Trajectory(
        trajectory.timestamps,
        transform_points(transform, trajectory.positions),
        transform[:3, :3] @ trajectory.rotations,
    )


# --- Geometry ---------------------------------------------------------------


def test_quaternion_round_trip_including_half_turns(rng):
    quaternions = rng.normal(size=(200, 4))
    quaternions[:3] = np.eye(4)[:3]  # 180 degrees about x, y and z.
    rotations = quaternions_to_matrices(quaternions)

    np.testing.assert_allclose(quaternions_to_matrices(matrices_to_quaternions(rotations)), rotations, atol=1e-12)


def test_quaternion_order_is_xyzw():
    quarter_turn_about_z = np.array([[0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    rotation = quaternions_to_matrices(quarter_turn_about_z)[0]
    np.testing.assert_allclose(rotation @ [1, 0, 0], [0, 1, 0], atol=1e-12)


@pytest.mark.parametrize("angle", [0.0, 1e-7, 0.5, 90.0, 180.0])
def test_rotation_angle_is_accurate_for_tiny_and_large_angles(angle):
    rotation = rotation_from_vector(np.radians(angle) * np.array([0.0, 0.6, 0.8]))
    assert rotation_angles_deg(rotation[None])[0] == pytest.approx(angle, abs=1e-10)


# --- Association ------------------------------------------------------------


def test_association_uses_nearest_pose_within_tolerance():
    index_est, index_gt = associate(np.array([0.009, 0.515, 3.0]), np.array([0.0, 0.01, 0.5, 1.0]), 0.02)
    assert index_est.tolist() == [0, 1]
    assert index_gt.tolist() == [1, 2]


def test_association_never_reuses_a_ground_truth_pose():
    index_est, index_gt = associate(np.array([0.99, 1.002, 1.01]), np.array([1.0]), 0.02)
    assert index_est.tolist() == [1]
    assert index_gt.tolist() == [0]


# --- Alignment and ATE ------------------------------------------------------


def test_rigidly_transformed_trajectory_has_zero_error(trajectory):
    result = evaluate_trajectory(moved(trajectory), trajectory, CONFIG)

    np.testing.assert_allclose(result.t_gt_est, np.linalg.inv(WORLD_CHANGE), atol=1e-10)

    for name in ("tracking/ate_rmse_m", "tracking/rotation_error_max_deg", *RPE_METRICS):
        assert result.metrics.values[name] == pytest.approx(0.0, abs=1e-9), name


def test_ate_matches_a_known_residual():
    # A symmetric +/- 0.1 m offset along z is orthogonal to the square, has zero
    # mean and zero torque, so no rigid motion can reduce it.
    square = np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]], dtype=float)
    offset = 0.1 * np.array([[0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, -1]])
    time = np.arange(4.0)
    result = evaluate_trajectory(Trajectory(time, square + offset), Trajectory(time, square), CONFIG)

    assert result.metrics.values["tracking/ate_rmse_m"] == pytest.approx(0.1)
    assert result.metrics.values["tracking/translation_error_max_m"] == pytest.approx(0.1)


def test_scale_error_is_not_corrected(trajectory):
    scaled = Trajectory(trajectory.timestamps, 1.1 * trajectory.positions, trajectory.rotations)
    centered = trajectory.positions - trajectory.positions.mean(axis=0)
    expected = 0.1 * np.sqrt(np.mean(np.sum(centered**2, axis=1)))

    result = evaluate_trajectory(scaled, trajectory, CONFIG)
    assert result.metrics.values["tracking/ate_rmse_m"] == pytest.approx(expected)


def test_alignment_never_returns_a_reflection(rng):
    points = rng.normal(size=(30, 3))
    transform, _ = align_rigid(points, points * [1, 1, -1])
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1.0)


@pytest.mark.parametrize("points", [np.eye(3)[:2], np.zeros((10, 3))], ids=["two poses", "stationary"])
def test_unalignable_trajectories_raise(points):
    with pytest.raises(DegenerateTrajectoryError):
        align_rigid(points, points)


def test_straight_line_reports_ate_but_not_absolute_rotation():
    time = np.arange(20.0)
    line = np.stack([time, 0 * time, 0 * time], axis=1)
    rotations = np.tile(np.eye(3), (20, 1, 1))
    result = evaluate_trajectory(Trajectory(time, line, rotations), Trajectory(time, line, rotations), CONFIG)

    assert result.metrics.values["tracking/ate_rmse_m"] == pytest.approx(0.0, abs=1e-9)
    assert not result.rotation_observable
    assert set(ROTATION_METRICS) <= set(result.metrics.unavailable)


def test_stationary_camera_still_reports_rpe():
    time = np.arange(5.0)
    still = Trajectory(time, np.zeros((5, 3)), np.tile(np.eye(3), (5, 1, 1)))
    metrics = evaluate_trajectory(still, still, CONFIG).metrics

    assert set(ATE_METRICS) <= set(metrics.unavailable)
    assert metrics.values["tracking/rpe_translation_rmse_m"] == 0.0


# --- Rotation error and RPE -------------------------------------------------


def test_constant_camera_rotation_offset_is_measured(trajectory):
    offset = rotation_from_vector(np.radians([0.0, 3.0, 0.0]))
    rotated = Trajectory(trajectory.timestamps, trajectory.positions, trajectory.rotations @ offset)
    metrics = evaluate_trajectory(rotated, trajectory, CONFIG).metrics

    assert metrics.values["tracking/rotation_error_mean_deg"] == pytest.approx(3.0)


def test_rpe_matches_constant_drift():
    # Every step is 1 cm too long and turns 0.5 degrees too far.
    steps = np.arange(30)
    time = steps.astype(float)
    ground_truth = Trajectory(time, np.stack([steps * 0.1, 0 * time, 0 * time], 1), np.tile(np.eye(3), (30, 1, 1)))

    step = make_transform(rotation_from_vector(np.radians([0, 0, 0.5])), np.array([0.11, 0, 0]))
    poses = np.stack([np.linalg.matrix_power(step, k) for k in steps])
    estimated = Trajectory(time, poses[:, :3, 3], poses[:, :3, :3])

    metrics = evaluate_trajectory(estimated, ground_truth, CONFIG).metrics
    assert metrics.values["tracking/rpe_translation_rmse_m"] == pytest.approx(0.01)
    assert metrics.values["tracking/rpe_rotation_rmse_deg"] == pytest.approx(0.5)

    # Rotation drift accumulates linearly with the interval.
    metrics = evaluate_trajectory(estimated, ground_truth, TrajectoryConfig(rpe_delta_frames=4)).metrics
    assert metrics.values["tracking/rpe_rotation_rmse_deg"] == pytest.approx(2.0)


def test_rpe_skips_pairs_that_span_a_tracking_gap():
    time = np.concatenate([np.arange(10.0), np.arange(50.0, 60.0)])
    rotations = np.tile(np.eye(3), (20, 1, 1))
    truth = np.stack([np.sin(time), np.cos(time), 0 * time], axis=1)
    jumped = truth + np.where(time >= 50, 5.0, 0.0)[:, None] * [1, 0, 0]

    metrics = evaluate_trajectory(Trajectory(time, jumped, rotations), Trajectory(time, truth, rotations), CONFIG).metrics
    assert metrics.values["tracking/rpe_translation_rmse_m"] == pytest.approx(0.0, abs=1e-9)


# --- Missing data -----------------------------------------------------------


def test_position_only_input_does_not_produce_se3_metrics(trajectory):
    positions_only = Trajectory(trajectory.timestamps, trajectory.positions)
    metrics = evaluate_trajectory(positions_only, trajectory, CONFIG).metrics

    assert "tracking/ate_rmse_m" in metrics.values
    assert set(ROTATION_METRICS + RPE_METRICS) <= set(metrics.unavailable)


def test_unsynchronized_clocks_are_reported(trajectory):
    shifted = Trajectory(trajectory.timestamps + 1e6, trajectory.positions, trajectory.rotations)
    metrics = evaluate_trajectory(shifted, trajectory, CONFIG).metrics

    assert metrics.values["tracking/associated_poses"] == 0
    assert "clocks" in metrics.unavailable["tracking/ate_rmse_m"]
