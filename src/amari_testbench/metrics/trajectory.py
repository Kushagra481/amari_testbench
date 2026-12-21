"""Tracking accuracy: pose association, SE(3) alignment, ATE and RPE.

Definitions follow Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM
Systems" (IROS 2012). No scale is estimated: RGB-D SLAM observes metric depth,
so a scale error is a real error and must not be corrected away.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import TrajectoryConfig
from ..geometry import make_transform, rotation_angles_deg, transform_points
from ..ingestion.trajectory_loader import Trajectory
from .result import MetricSet

ATE_METRICS = (
    "tracking/ate_rmse_m",
    "tracking/translation_error_mean_m",
    "tracking/translation_error_median_m",
    "tracking/translation_error_max_m",
)
ROTATION_METRICS = (
    "tracking/rotation_error_mean_deg",
    "tracking/rotation_error_rmse_deg",
    "tracking/rotation_error_max_deg",
)
RPE_METRICS = (
    "tracking/rpe_translation_rmse_m",
    "tracking/rpe_translation_mean_m",
    "tracking/rpe_rotation_rmse_deg",
    "tracking/rpe_rotation_mean_deg",
)
ASSOCIATION_METRICS = ("tracking/associated_poses", "tracking/association_pct")

MIN_ALIGNMENT_POSES = 3

# Motion smaller than this cannot constrain an alignment.
MIN_SPREAD_M = 1e-3

# If the second principal spread is below this fraction of the first, the path
# is a line and the rotation about that line is unobservable.
MIN_SPREAD_RATIO = 1e-3

# An RPE pair may span at most this multiple of its nominal duration. Longer
# spans mean tracking was lost in between.
MAX_INTERVAL_STRETCH = 1.5


class DegenerateTrajectoryError(ValueError):
    """Positions do not constrain a rigid alignment at all."""


@dataclass
class TrajectoryResult:
    """Tracking metrics plus the intermediate data needed for plots and maps.

    ``t_gt_est`` maps estimated-world coordinates to ground-truth-world ones.
    It is None if no alignment exists. ``rotation_observable`` is False for
    straight-line motion, in which case the transform is good enough for ATE
    but must not be used to move a map or compare orientations.
    """

    metrics: MetricSet = field(default_factory=MetricSet)
    t_gt_est: np.ndarray | None = None
    rotation_observable: bool = False
    timestamps: np.ndarray = field(default_factory=lambda: np.empty(0))
    translation_errors_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    rotation_errors_deg: np.ndarray | None = None


def associate(
    timestamps_est: np.ndarray, timestamps_gt: np.ndarray, max_difference_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pair every estimated pose with its nearest ground-truth pose in time.

    Both inputs must be strictly increasing. Each ground-truth pose is used at
    most once; if two estimates share a nearest neighbour, the closer one wins.

    Returns:
        Matching index arrays into the estimated and ground-truth trajectories.
    """
    # Compare the neighbours on either side of each insertion point.
    right = np.clip(np.searchsorted(timestamps_gt, timestamps_est), 0, len(timestamps_gt) - 1)
    left = np.maximum(right - 1, 0)
    use_left = np.abs(timestamps_gt[left] - timestamps_est) <= np.abs(timestamps_gt[right] - timestamps_est)
    nearest = np.where(use_left, left, right)
    difference = np.abs(timestamps_gt[nearest] - timestamps_est)

    # Visit candidates from best to worst; np.unique keeps the first visit.
    order = np.argsort(difference, kind="stable")
    order = order[difference[order] <= max_difference_s]
    _, first_visit = np.unique(nearest[order], return_index=True)

    index_est = np.sort(order[first_visit])
    return index_est, nearest[index_est]


def align_rigid(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, bool]:
    """Find the rigid transform minimizing ``||target - T(source)||`` (Umeyama, no scale).

    Args:
        source: (N, 3) points to move.
        target: (N, 3) corresponding reference points.

    Returns:
        The 4x4 transform, and whether its rotation is fully observable. The
        latter is False for collinear points.

    Raises:
        DegenerateTrajectoryError: Fewer than three points, or no motion.
    """
    if len(source) < MIN_ALIGNMENT_POSES:
        raise DegenerateTrajectoryError(
            f"rigid alignment needs at least {MIN_ALIGNMENT_POSES} associated poses, got {len(source)}"
        )

    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_centered, target_centered = source - source_mean, target - target_mean

    observable = True

    for name, points in (("estimated", source_centered), ("ground-truth", target_centered)):
        # Singular values divided by sqrt(N) are standard deviations in metres.
        spread = np.linalg.svd(points, compute_uv=False) / np.sqrt(len(points))

        if spread[0] < MIN_SPREAD_M:
            raise DegenerateTrajectoryError(f"{name} trajectory is stationary, so rotation is undefined")

        observable = observable and bool(spread[1] / spread[0] >= MIN_SPREAD_RATIO)

    u, _, vt = np.linalg.svd(target_centered.T @ source_centered)

    # Without this sign flip, noisy or planar data can yield a reflection.
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ correction @ vt

    return make_transform(rotation, target_mean - rotation @ source_mean), observable


def relative_pose_errors(
    timestamps: np.ndarray,
    rotations_gt: np.ndarray,
    positions_gt: np.ndarray,
    rotations_est: np.ndarray,
    positions_est: np.ndarray,
    delta: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute RPE between associated poses i and i + delta.

    The error is ``E = (Q_i^-1 Q_j)^-1 (P_i^-1 P_j)`` with ground truth Q and
    estimate P. RPE needs no alignment, because any constant world transform
    cancels out.

    Returns:
        Translation errors in metres and rotation errors in degrees. Pairs that
        span a tracking gap are left out.
    """
    if len(timestamps) <= delta:
        return np.empty(0), np.empty(0)

    # Leave out pairs whose duration shows that poses are missing in between.
    duration = timestamps[delta:] - timestamps[:-delta]
    nominal = delta * np.median(np.diff(timestamps))
    i = np.flatnonzero(duration <= MAX_INTERVAL_STRETCH * nominal)
    j = i + delta

    def relative_motion(rotations: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inverse = rotations[i].transpose(0, 2, 1)
        return inverse @ rotations[j], np.einsum("nij,nj->ni", inverse, positions[j] - positions[i])

    motion_r_gt, motion_t_gt = relative_motion(rotations_gt, positions_gt)
    motion_r_est, motion_t_est = relative_motion(rotations_est, positions_est)

    # |R_gt^T (t_est - t_gt)| equals |t_est - t_gt|: rotation preserves length.
    translation_errors = np.linalg.norm(motion_t_est - motion_t_gt, axis=1)
    rotation_errors = rotation_angles_deg(motion_r_gt.transpose(0, 2, 1) @ motion_r_est)
    return translation_errors, rotation_errors


def evaluate_trajectory(
    estimated: Trajectory | None, ground_truth: Trajectory | None, config: TrajectoryConfig
) -> TrajectoryResult:
    """Compute every tracking metric the available data supports."""
    result = TrajectoryResult()
    metrics = result.metrics
    pose_metrics = ATE_METRICS + ROTATION_METRICS + RPE_METRICS

    if estimated is None or ground_truth is None:
        missing = "estimated" if estimated is None else "ground-truth"
        metrics.mark_unavailable(pose_metrics + ASSOCIATION_METRICS, f"no {missing} trajectory")
        return result

    index_est, index_gt = associate(
        estimated.timestamps, ground_truth.timestamps, config.max_time_difference_s
    )
    metrics.set("tracking/associated_poses", len(index_est))
    metrics.set("tracking/association_pct", 100.0 * len(index_est) / len(estimated))

    if len(index_est) == 0:
        metrics.mark_unavailable(
            pose_metrics, f"no poses associated within {config.max_time_difference_s} s; check the clocks"
        )
        return result

    if len(index_est) < len(estimated):
        metrics.warnings.append(
            f"{len(estimated) - len(index_est)} of {len(estimated)} estimated poses have no ground truth "
            f"within {config.max_time_difference_s} s and were not scored"
        )

    result.timestamps = estimated.timestamps[index_est]
    positions_est, positions_gt = estimated.positions[index_est], ground_truth.positions[index_gt]
    has_rotations = estimated.rotations is not None and ground_truth.rotations is not None

    # RPE is independent of alignment, so it survives a degenerate trajectory.
    if has_rotations:
        _add_rpe(
            metrics,
            relative_pose_errors(
                result.timestamps,
                ground_truth.rotations[index_gt],
                positions_gt,
                estimated.rotations[index_est],
                positions_est,
                config.rpe_delta_frames,
            ),
        )
    else:
        metrics.mark_unavailable(
            ROTATION_METRICS + RPE_METRICS,
            "requires full 6-DoF poses in both trajectories; position-only values are not substituted",
        )

    try:
        result.t_gt_est, result.rotation_observable = align_rigid(positions_est, positions_gt)
    except DegenerateTrajectoryError as error:
        metrics.mark_unavailable(ATE_METRICS + ROTATION_METRICS, str(error))
        return result

    aligned = transform_points(result.t_gt_est, positions_est)
    result.translation_errors_m = np.linalg.norm(aligned - positions_gt, axis=1)
    _add_ate(metrics, result.translation_errors_m)

    if not result.rotation_observable:
        reason = "trajectory is a straight line, so the alignment rotation is not observable"
        metrics.warnings.append(reason)
        metrics.mark_unavailable(ROTATION_METRICS, reason)
    elif has_rotations:
        rotations_aligned = result.t_gt_est[:3, :3] @ estimated.rotations[index_est]
        difference = ground_truth.rotations[index_gt].transpose(0, 2, 1) @ rotations_aligned
        result.rotation_errors_deg = rotation_angles_deg(difference)
        _add_rotation(metrics, result.rotation_errors_deg)

    return result


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _add_ate(metrics: MetricSet, errors: np.ndarray) -> None:
    metrics.set("tracking/ate_rmse_m", _rmse(errors))
    metrics.set("tracking/translation_error_mean_m", np.mean(errors))
    metrics.set("tracking/translation_error_median_m", np.median(errors))
    metrics.set("tracking/translation_error_max_m", np.max(errors))


def _add_rotation(metrics: MetricSet, errors: np.ndarray) -> None:
    metrics.set("tracking/rotation_error_mean_deg", np.mean(errors))
    metrics.set("tracking/rotation_error_rmse_deg", _rmse(errors))
    metrics.set("tracking/rotation_error_max_deg", np.max(errors))


def _add_rpe(metrics: MetricSet, errors: tuple[np.ndarray, np.ndarray]) -> None:
    translation, rotation = errors

    if len(translation) == 0:
        metrics.mark_unavailable(RPE_METRICS, "no pose pairs span the configured RPE interval")
        return

    metrics.set("tracking/rpe_translation_rmse_m", _rmse(translation))
    metrics.set("tracking/rpe_translation_mean_m", np.mean(translation))
    metrics.set("tracking/rpe_rotation_rmse_deg", _rmse(rotation))
    metrics.set("tracking/rpe_rotation_mean_deg", np.mean(rotation))
