"""The compiled solvers, checked against known answers and numeric derivatives."""

from __future__ import annotations

import numpy as np
import pytest

from amari import amari_core
from amari.poses import backproject, invert, pixel_grid, project, rotation_angle_deg

from .conftest import INTRINSICS, make_pose


def scene(rng, count=200):
    return rng.uniform([-1.5, -1, 2], [1.5, 1, 5], (count, 3))


def test_refine_pose_recovers_the_true_pose_despite_outliers(rng):
    truth = make_pose([0.1, -0.2, 0.05], [0.2, -0.1, 0.3])
    points = scene(rng)
    pixels, _ = project(truth, points, INTRINSICS)
    pixels[:40] += rng.uniform(30, 80, (40, 2))
    start = make_pose([0.02, 0.03, -0.02], [0.05, 0.04, -0.03]) @ truth

    pose, errors, _ = amari_core.refine_pose(start, points, pixels, np.ones(200), INTRINSICS, 1.5, 50)

    assert np.abs(pose - truth).max() < 0.02
    assert (errors[40:] < 2.0).all() and (errors[:40] > 20).all()


def test_information_equals_numeric_jacobian(rng):
    pose, points = make_pose([0.1, 0.2, 0.0], [0.1, 0.0, 0.2]), scene(rng, 30)
    pixels, _ = project(pose, points, INTRINSICS)
    weights = rng.uniform(0.2, 1.0, 30)
    _, _, information = amari_core.refine_pose(pose, points, pixels, weights, INTRINSICS, 2.0, 0)

    step, columns = 1e-6, []

    for axis in range(6):
        delta = np.zeros(6)
        delta[axis] = step
        moved = make_pose(delta[3:], delta[:3]) @ pose
        columns.append((project(moved, points, INTRINSICS)[0] - pixels).ravel() / step)

    jacobian = np.array(columns).T
    expected = jacobian.T @ (np.repeat(weights, 2)[:, None] * jacobian)
    np.testing.assert_allclose(information, expected, rtol=1e-3, atol=1e-3 * np.abs(expected).max())


def test_points_behind_the_camera_give_infinite_error():
    points = np.array([[0, 0, -2.0], [0, 0, 2.0]])
    _, errors, _ = amari_core.refine_pose(np.eye(4), points, np.tile([320.0, 240.0], (2, 1)), np.ones(2), INTRINSICS)
    assert np.isinf(errors[0]) and errors[1] < 1e-9


def ba_problem(rng, noise_px=0.0):
    poses = [make_pose([0, 0.04 * i, 0], [-0.15 * i, 0, 0]) for i in range(5)]
    points = scene(rng, 80)
    cameras, indices = np.divmod(np.arange(5 * 80), 80)
    observed = [project(pose, points, INTRINSICS) for pose in poses]
    pixels = np.concatenate([item[0] for item in observed]) + rng.normal(0, noise_px, (400, 2))
    depths = np.concatenate([item[1] for item in observed])
    return poses, points, cameras.astype(np.int32), indices.astype(np.int32), pixels, depths


def test_bundle_adjustment_recovers_poses_and_points(rng):
    poses, points, cameras, indices, pixels, depths = ba_problem(rng)
    start = [poses[0]] + [make_pose(rng.normal(0, 0.01, 3), rng.normal(0, 0.02, 3)) @ pose for pose in poses[1:]]

    refined, solved, before, after = amari_core.bundle_adjust(
        start, [True] + [False] * 4, points + rng.normal(0, 0.05, points.shape), cameras, indices, pixels,
        np.ones(400), depths, 10.0, INTRINSICS, 2.0, 50,
    )  # fmt: skip

    assert after < 1e-6 * before
    assert max(np.abs(a - b).max() for a, b in zip(refined, poses)) < 1e-4
    assert np.abs(solved - points).max() < 1e-3
    np.testing.assert_array_equal(refined[0], poses[0])  # Fixed poses stay untouched.


def test_depth_prior_fixes_the_scale(rng):
    """Reprojection cannot see a wrong global scale; the depth prior must correct it."""
    poses, points, cameras, indices, pixels, depths = ba_problem(rng)
    shrunk = [pose.copy() for pose in poses]

    for pose in shrunk:
        pose[:3, 3] *= 0.8

    arguments = (shrunk, [True] + [False] * 4, points * 0.8, cameras, indices, pixels, np.ones(400), depths)
    with_prior = amari_core.bundle_adjust(*arguments, 10.0, INTRINSICS, 2.0, 100)[1]
    without_prior = amari_core.bundle_adjust(*arguments, 0.0, INTRINSICS, 2.0, 100)[1]

    assert np.median(with_prior[:, 2] / points[:, 2]) == pytest.approx(1.0, abs=0.01)
    assert np.median(without_prior[:, 2] / points[:, 2]) == pytest.approx(0.8, abs=0.01)


def test_bundle_adjustment_rejects_bad_input():
    empty = np.empty((0, 2)), np.empty(0), np.empty(0)
    with pytest.raises(ValueError, match="at least one pose must be fixed"):
        amari_core.bundle_adjust([np.eye(4)], [False], np.zeros((1, 3)), np.empty(0, np.int32),
                                 np.empty(0, np.int32), *empty, 1.0, INTRINSICS)  # fmt: skip


def test_astar_length_in_free_space():
    path, _ = amari_core.astar(np.ones((10, 10, 1), np.float32), (0, 0, 0), (9, 9, 0))
    assert path[0] == [0, 0, 0] and path[-1] == [9, 9, 0] and len(path) == 10


def test_astar_goes_around_walls_without_cutting_corners():
    cost = np.ones((9, 9, 1), np.float32)
    cost[4, :8] = 0
    path = np.array(amari_core.astar(cost, (0, 0, 0), (8, 0, 0))[0])
    assert (cost[tuple(path.T)] > 0).all()
    assert [4, 8, 0] in path.tolist()
    # Entering the gap diagonally would touch the end of the wall.
    assert [3, 8, 0] in path.tolist() and [5, 8, 0] in path.tolist()


def test_astar_is_optimal(rng):
    """Same cost as Dijkstra (SciPy) on a random weighted grid."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    cost = rng.uniform(1, 4, (12, 12, 1)).astype(np.float32)
    rows, columns, weights = [], [], []

    for x in range(12):
        for y in range(12):
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < 12 and 0 <= ny < 12:
                    rows.append(12 * x + y)
                    columns.append(12 * nx + ny)
                    weights.append(np.hypot(dx, dy) * 0.5 * (cost[x, y, 0] + cost[nx, ny, 0]))

    graph = coo_matrix((weights, (rows, columns)), shape=(144, 144))
    expected = dijkstra(graph, directed=False, indices=0)[143]
    path = np.array(amari_core.astar(cost, (0, 0, 0), (11, 11, 0))[0])
    values = cost[tuple(path.T)]
    actual = (np.linalg.norm(np.diff(path, axis=0), axis=1) * 0.5 * (values[1:] + values[:-1])).sum()
    assert actual == pytest.approx(expected, rel=1e-5)


def test_astar_reports_unreachable_goals():
    cost = np.ones((5, 5, 1), np.float32)
    cost[2] = 0
    path, expanded = amari_core.astar(cost, (0, 0, 0), (4, 4, 0))
    assert path == [] and expanded == 10


def test_pose_helpers_are_consistent(rng):
    pose = make_pose([0.3, -0.1, 0.2], [1, 2, 3])
    np.testing.assert_allclose(invert(pose) @ pose, np.eye(4), atol=1e-12)
    assert rotation_angle_deg(make_pose([0, np.radians(20), 0], [0, 0, 0])[:3, :3]) == pytest.approx(20)

    pixels = pixel_grid(480, 640, 40).astype(float)
    depth = rng.uniform(1, 4, len(pixels))
    points = backproject(pose, pixels, depth, INTRINSICS)
    projected, projected_depth = project(invert(pose), points, INTRINSICS)
    np.testing.assert_allclose(projected, pixels, atol=1e-9)
    np.testing.assert_allclose(projected_depth, depth)
