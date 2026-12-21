"""Reconstruction quality, computed with Open3D. All distances are in metres."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import open3d as o3d

from ..config import ReconstructionConfig
from .result import MetricSet

DISTANCE_METRICS = (
    "reconstruction/accuracy_mean_m",
    "reconstruction/completeness_mean_m",
    "reconstruction/chamfer_m",
    "reconstruction/point_to_point_rmse_m",
)
PLANE_METRIC = "reconstruction/point_to_plane_rmse_m"


@dataclass
class ReconstructionResult:
    """Reconstruction metrics and a record of how the comparison was made."""

    metrics: MetricSet = field(default_factory=MetricSet)
    # Transform taking the exported cloud into the ground-truth frame.
    t_gt_reconstruction: np.ndarray | None = None
    details: dict[str, object] = field(default_factory=dict)


def metric_names(thresholds_m: list[float]) -> list[str]:
    """List every reconstruction metric for the given thresholds."""
    names = [*DISTANCE_METRICS, PLANE_METRIC]

    for threshold in thresholds_m:
        names += [f"reconstruction/{kind}_{_label(threshold)}" for kind in ("precision", "recall", "f_score")]

    return names


def nearest_neighbors(query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the distance to, and index of, the nearest reference point of each query point."""
    search = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(np.ascontiguousarray(reference)))
    search.knn_index()
    index, squared = search.knn_search(o3d.core.Tensor(np.ascontiguousarray(query)), 1)

    # Open3D returns squared distances.
    return np.sqrt(squared.numpy().reshape(-1)), index.numpy().reshape(-1)


def evaluate_reconstruction(
    reconstruction: o3d.geometry.PointCloud,
    ground_truth: o3d.geometry.PointCloud,
    t_gt_reconstruction: np.ndarray,
    config: ReconstructionConfig,
) -> ReconstructionResult:
    """Compare a reconstruction against ground truth.

    Args:
        reconstruction: Cloud in its exported coordinate frame.
        ground_truth: Cloud in the ground-truth world frame.
        t_gt_reconstruction: Transform between the two frames. The caller has
            to supply it, so that no frame is ever assumed implicitly.
        config: Thresholds, downsampling and registration settings.
    """
    result = ReconstructionResult(t_gt_reconstruction=t_gt_reconstruction)
    metrics = result.metrics

    # Copy first: Open3D's transform() modifies the cloud in place.
    source = o3d.geometry.PointCloud(reconstruction).transform(t_gt_reconstruction)
    target = ground_truth

    if config.voxel_size_m is not None:
        source = source.voxel_down_sample(config.voxel_size_m)
        target = target.voxel_down_sample(config.voxel_size_m)

    result.details = {
        "registration": config.registration,
        "reconstruction_points_evaluated": len(source.points),
        "ground_truth_points_evaluated": len(target.points),
    }

    if config.registration == "icp" and not _register(source, target, result, config):
        return result

    points, reference = np.asarray(source.points), np.asarray(target.points)
    to_reference, index = nearest_neighbors(points, reference)
    to_reconstruction, _ = nearest_neighbors(reference, points)

    metrics.set("reconstruction/accuracy_mean_m", to_reference.mean())
    metrics.set("reconstruction/completeness_mean_m", to_reconstruction.mean())
    metrics.set("reconstruction/chamfer_m", 0.5 * (to_reference.mean() + to_reconstruction.mean()))
    metrics.set("reconstruction/point_to_point_rmse_m", np.sqrt(np.mean(to_reference**2)))

    _add_point_to_plane(metrics, points, reference[index], target, index)

    for threshold in config.f_score_thresholds_m:
        precision = float(np.mean(to_reference <= threshold))
        recall = float(np.mean(to_reconstruction <= threshold))
        total = precision + recall

        metrics.set(f"reconstruction/precision_{_label(threshold)}", precision)
        metrics.set(f"reconstruction/recall_{_label(threshold)}", recall)
        # The harmonic mean tends to 0 when both terms are 0.
        metrics.set(f"reconstruction/f_score_{_label(threshold)}", 2 * precision * recall / total if total else 0.0)

    return result


def _label(threshold_m: float) -> str:
    """Format a threshold for a metric name, e.g. 0.05 -> 'at_50mm'."""
    return f"at_{threshold_m * 1000:g}mm"


def _add_point_to_plane(
    metrics: MetricSet,
    points: np.ndarray,
    matches: np.ndarray,
    target: o3d.geometry.PointCloud,
    index: np.ndarray,
) -> None:
    """Measure the distance along the ground-truth normal at each nearest neighbour."""
    if not target.has_normals():
        metrics.mark_unavailable([PLANE_METRIC], "ground-truth cloud has no normals")
        return

    normals = np.asarray(target.normals)[index]
    lengths = np.linalg.norm(normals, axis=1)

    # Downsampling averages normals, and opposing ones can cancel to zero.
    valid = lengths > 1e-6

    if not valid.any():
        metrics.mark_unavailable([PLANE_METRIC], "ground-truth normals are degenerate after downsampling")
        return

    unit = normals[valid] / lengths[valid, None]
    distances = np.einsum("ni,ni->n", points[valid] - matches[valid], unit)
    metrics.set(PLANE_METRIC, np.sqrt(np.mean(distances**2)))


def _register(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    result: ReconstructionResult,
    config: ReconstructionConfig,
) -> bool:
    """Refine the fit with point-to-point ICP, moving ``source`` in place.

    Returns:
        False if ICP failed, in which case all metrics are marked unavailable.
    """
    registration = o3d.pipelines.registration.registration_icp(
        source, target, config.icp_max_distance_m, np.eye(4)
    )
    correction = registration.transformation
    result.details["icp_fitness"] = float(registration.fitness)
    result.details["icp_inlier_rmse_m"] = float(registration.inlier_rmse)
    result.details["icp_correction"] = np.asarray(correction).tolist()

    if registration.fitness < config.icp_min_fitness:
        result.metrics.mark_unavailable(
            metric_names(config.f_score_thresholds_m),
            f"ICP fitness {registration.fitness:.3f} is below icp_min_fitness={config.icp_min_fitness}",
        )
        return False

    source.transform(correction)
    result.t_gt_reconstruction = correction @ result.t_gt_reconstruction
    result.metrics.warnings.append(
        "reconstruction was refined with ICP before scoring, which can hide drift between trajectory and map"
    )
    return True
