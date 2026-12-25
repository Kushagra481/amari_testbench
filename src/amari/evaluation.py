"""Offline evaluation against ground truth.

This is the only module, apart from the viewer's optional reference overlay,
that reads reference poses or sensor depth. It runs after both passes and
writes ``evaluation.json`` next to their outputs.

A monocular system has no measured scale. Trajectories are therefore aligned
with a similarity transform. The estimated scale factor is always reported next
to the errors, together with the error of a rigid alignment without scaling.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from amari_testbench.errors import InputError

from .config import DatasetConfig
from .dataset import TumSequence
from .poses import backproject, pixel_grid
from .records import RecordReader

REFERENCE_STEP = 10  # Every n-th frame contributes to the reference geometry.
REFERENCE_VOXEL_M = 0.02
REFERENCE_RANGE_M = 4.0  # Kinect depth is unreliable beyond that.
GEOMETRY_THRESHOLD_M = 0.05
MAX_TIME_DIFFERENCE_S = 0.02  # Between a frame and its reference pose.


def evaluate_trajectory(sequence: TumSequence, timestamps: np.ndarray, poses: np.ndarray) -> dict[str, Any]:
    """ATE and RPE of camera-to-world poses, computed with evo."""
    from evo.core import metrics, sync
    from evo.core.trajectory import PoseTrajectory3D

    rows = sequence.reference_trajectory()
    reference = PoseTrajectory3D(rows[:, 1:4], rows[:, [7, 4, 5, 6]], rows[:, 0])
    estimate = PoseTrajectory3D(poses_se3=list(poses), timestamps=np.asarray(timestamps))
    reference, estimate = sync.associate_trajectories(reference, estimate, max_diff=MAX_TIME_DIFFERENCE_S)

    rigid = copy.deepcopy(estimate)
    rigid.align(reference)
    rotation, translation, scale = estimate.align(reference, correct_scale=True)

    def ape(trajectory: PoseTrajectory3D) -> metrics.APE:
        result = metrics.APE(metrics.PoseRelation.translation_part)
        result.process_data((reference, trajectory))
        return result

    def rpe(relation: metrics.PoseRelation) -> float:
        # One second at 30 Hz: long enough to show drift, not just jitter.
        result = metrics.RPE(relation, delta=30, delta_unit=metrics.Unit.frames, all_pairs=True)
        result.process_data((reference, estimate))
        return float(result.get_statistic(metrics.StatisticsType.rmse))

    similarity = ape(estimate)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = scale * rotation, translation

    return {
        "ate_rmse_m": float(similarity.get_statistic(metrics.StatisticsType.rmse)),
        "ate_max_m": float(similarity.get_statistic(metrics.StatisticsType.max)),
        "ate_rmse_without_scaling_m": float(ape(rigid).get_statistic(metrics.StatisticsType.rmse)),
        "rpe_translation_m": rpe(metrics.PoseRelation.translation_part),
        "rpe_rotation_deg": rpe(metrics.PoseRelation.rotation_angle_deg),
        "scale_factor": float(scale),
        "reference_length_m": float(reference.path_length),
        "associated_poses": int(estimate.num_poses),
        "reference_from_map": transform.tolist(),
    }


def position_errors(
    sequence: TumSequence, timestamps: np.ndarray, positions: np.ndarray, reference_from_map: np.ndarray
) -> np.ndarray:
    """Distance to the reference position per frame, NaN where there is no reference."""
    rows = sequence.reference_trajectory()
    after = np.clip(np.searchsorted(rows[:, 0], timestamps), 1, len(rows) - 1)
    nearest = after - (timestamps - rows[after - 1, 0] < rows[after, 0] - timestamps)
    aligned = positions @ reference_from_map[:3, :3].T + reference_from_map[:3, 3]
    errors = np.linalg.norm(aligned - rows[nearest, 1:4], axis=1)
    return np.where(np.abs(rows[nearest, 0] - timestamps) <= MAX_TIME_DIFFERENCE_S, errors, np.nan)


def evaluate_frontend(directory: Path) -> dict[str, Any]:
    """Score the online poses of a frontend run."""
    records = RecordReader(directory)
    sequence = _sequence(records)
    summary = pd.DataFrame(records.frames)
    poses, matches, inliers, supporters = [], 0, 0, {"orb": 0, "moe": 0}
    router = []

    for _, arrays in records:
        poses.append(arrays["pose"])
        matches += len(arrays["matches"])
        inliers += int(arrays["match_inliers"].sum())

        for index, name in enumerate(supporters):
            supporters[name] += int((arrays["pose_inliers"] & (arrays["source"] == index)).sum())

        if "moe_router" in arrays:
            router.append(arrays["moe_router"])

    result = {
        "trajectory": evaluate_trajectory(sequence, summary["timestamp"].to_numpy(), np.array(poses)),
        "tracking": {
            "frames": len(records),
            "tracked_fraction": float((summary["status"] != "predicted").mean()),
            "keyframes": int(summary["is_keyframe"].sum()),
            "match_inlier_ratio": inliers / max(matches, 1),
            "mean_pose_inliers": float(summary["pose_inliers"].mean()),
            "mean_orb_pose_inliers": supporters["orb"] / len(records),
            "mean_moe_pose_inliers": supporters["moe"] / len(records),
        },
        "runtime": {
            **{f"mean_{key}": value for key, value in records.manifest["mean_timings_ms"].items()},
            "peak_gpu_mb": records.manifest["peak_gpu_mb"],
            "wall_time_s": records.manifest["wall_time_s"],
        },
    }

    if router:
        from .moe.model import ROUTE_NAMES

        # Internal diagnostics: which experts were chosen, and how often.
        chosen = np.argmax(router, axis=1)
        result["diagnostics"] = {f"router_{name}": float((chosen == i).mean()) for i, name in enumerate(ROUTE_NAMES)}

    return _write(directory, result)


def evaluate_backend(directory: Path, frontend: Path) -> dict[str, Any]:
    """Score a backend run: rendering, geometry, memory, runtime, planning."""
    records = RecordReader(frontend)
    sequence = _sequence(records)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    timeline = pd.read_csv(directory / "timeline.csv")

    with np.load(directory / "poses.npz") as data:
        # The map lives in the frame of the revised poses, so align with those.
        trajectory = evaluate_trajectory(sequence, timeline["timestamp"].to_numpy(), data["final"])

    transform = np.array(trajectory["reference_from_map"])
    reference = cKDTree(reference_cloud(sequence, directory.parents[2] / "reference"))
    keyframes = timeline[timeline["is_keyframe"] & ~timeline["withheld"]]

    result = {
        "trajectory_after_revision": trajectory,
        "rendering": _evaluate_rendering(directory, sequence, manifest["withheld_frames"]),
        "geometry": _evaluate_geometry(directory, transform, reference),
        "planning": _evaluate_planning(directory, manifest, transform, reference),
        "memory": {
            "peak_gpu_mb": manifest["peak_gpu_mb"],
            "peak_process_rss_mb": manifest["peak_process_rss_mb"],
            "peak_map_gpu_mb": float(keyframes["map_gpu_mb"].max()),
            "mean_map_gpu_mb": float(keyframes["map_gpu_mb"].mean()),
            "peak_map_cpu_mb": float(timeline["map_cpu_mb"].max()),
            "final_gaussians": manifest["gaussians"],
        },
        "runtime": {
            "mean_mapping_ms": float(timeline["mapping_ms"].mean()),
            "mean_render_ms": float(timeline["render_ms"].mean()),
            "wall_time_s": manifest["wall_time_s"],
        },
        "diagnostics": {
            "well_constrained_fraction": float(timeline["info_well_constrained"].mean()),
            "median_min_eigenvalue": float(timeline["info_min_eigenvalue"].median()),
            "median_condition": float(timeline["info_condition"].median()),
            "skipped_keyframes": int((keyframes["added"] == 0).sum()),
        },
    }
    return _write(directory, result)


def reference_cloud(sequence: TumSequence, cache: Path) -> np.ndarray:
    """Point cloud from sensor depth and ground-truth poses, in the reference frame."""
    settings = sequence.config
    selection = f"{settings.first_frame}_{settings.max_frames}_{settings.stride}"
    path = cache / f"{sequence.name}_{selection}.npy"

    if path.is_file():
        return np.load(path)

    points = []
    poses = sequence.reference_poses()

    for index in range(0, len(sequence), REFERENCE_STEP):
        depth = sequence.reference_depth(index)

        if depth is None or poses[index] is None:
            continue

        pixels = pixel_grid(*depth.shape, 2)
        z = depth[pixels[:, 1], pixels[:, 0]]
        valid = (z > 0.3) & (z < REFERENCE_RANGE_M)
        points.append(_thin(backproject(poses[index], pixels[valid], z[valid], sequence.intrinsics)))

    if not points:
        raise InputError(f"{sequence.path}: no frame has both sensor depth and a reference pose")

    cloud = _thin(np.concatenate(points))
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, cloud)
    return cloud


def _thin(points: np.ndarray) -> np.ndarray:
    """Keep one point per voxel."""
    _, first = np.unique(np.floor(points / REFERENCE_VOXEL_M).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(first)]


def _evaluate_rendering(directory: Path, sequence: TumSequence, frames: list[int]) -> dict[str, float]:
    """Compare renders of withheld frames with clean images."""
    import cv2
    import lpips
    import torch
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    network = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    result: dict[str, float] = {"withheld_frames": len(frames)}

    for stage in ("online", "final"):
        psnr, dssim, perceptual = [], [], []

        for frame_id in frames:
            path = directory / "views" / f"{frame_id:06d}_{stage}.png"
            rendered = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            size = rendered.shape[1::-1]
            target = cv2.resize(sequence.clean_image(frame_id), size, interpolation=cv2.INTER_AREA)
            psnr.append(peak_signal_noise_ratio(target, rendered, data_range=255))
            ssim = structural_similarity(
                target, rendered, channel_axis=2, data_range=255, gaussian_weights=True, sigma=1.5,
                use_sample_covariance=False,
            )  # fmt: skip
            dssim.append((1 - ssim) / 2)

            with torch.no_grad():
                a, b = (torch.from_numpy(x).permute(2, 0, 1)[None].cuda() / 127.5 - 1 for x in (target, rendered))
                perceptual.append(float(network(a, b)))

        # "online" renders right after the frame arrives, "final" after the last one.
        suffix = "" if stage == "final" else "_online"
        result[f"psnr_db{suffix}"] = float(np.mean(psnr))
        result[f"dssim{suffix}"] = float(np.mean(dssim))
        result[f"lpips{suffix}"] = float(np.mean(perceptual))

    return result


def _evaluate_geometry(directory: Path, transform: np.ndarray, reference: cKDTree) -> dict[str, float]:
    """Distance between Gaussian centres and the reference surface, both ways."""
    with np.load(directory / "final_gaussians.npz") as data:
        points = data["means"][data["logit_opacity"] > 0]  # Opacity above 0.5.

    points = points @ transform[:3, :3].T + transform[:3, 3]
    accuracy = reference.query(points)[0]
    completeness = cKDTree(points).query(reference.data)[0]
    precision = float((accuracy < GEOMETRY_THRESHOLD_M).mean())
    recall = float((completeness < GEOMETRY_THRESHOLD_M).mean())

    return {
        # Medians: monocular depth also covers areas the depth sensor never saw,
        # and those would dominate a mean.
        "accuracy_median_m": float(np.median(accuracy)),
        "completeness_median_m": float(np.median(completeness)),
        "precision_5cm": precision,
        "recall_5cm": recall,
        "f_score_5cm": 2 * precision * recall / max(precision + recall, 1e-12),
    }


def _evaluate_planning(
    directory: Path, manifest: dict[str, Any], transform: np.ndarray, reference: cKDTree
) -> dict[str, float]:
    """Planner statistics, and a check of the paths against reference geometry."""
    plans = json.loads((directory / "plans.json").read_text(encoding="utf-8"))
    found = [plan for plan in plans if plan["status"] == "ok"]
    scale = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    radius = manifest["config"]["navigation"]["robot_radius_m"] * scale
    latency = [plan["planning_ms"] for plan in plans]
    clearances, colliding = [], []

    for plan in found:
        path = np.array(plan["path"]) @ transform[:3, :3].T + transform[:3, 3]
        distance = reference.query(path)[0]
        clearances.append(distance.min())
        colliding.append((distance < radius).mean())

    def mean(values: list[float]) -> float:
        return float(np.mean(values)) if len(values) else float("nan")

    return {
        "requests": len(plans),
        "success_fraction": len(found) / len(plans) if plans else float("nan"),
        **{f"replans_{reason}": sum(plan["reason"] == reason for plan in plans) for reason in ("blocked", "off_path")},
        "latency_mean_ms": mean(latency),
        "latency_p95_ms": float(np.percentile(latency, 95)) if latency else float("nan"),
        "path_length_mean_m": mean([plan["length_m"] * scale for plan in found]),
        "map_clearance_mean_m": mean([plan["clearance_m"] * scale for plan in found]),
        # Against the sensor-based reference, not against the system's own map.
        "reference_clearance_mean_m": mean(clearances),
        "reference_collision_fraction": mean(colliding),
        "unknown_fraction": mean([plan["unknown_fraction"] for plan in found]),
    }


def _sequence(records: RecordReader) -> TumSequence:
    return TumSequence(DatasetConfig(**records.manifest["config"]["dataset"]))


def _write(directory: Path, result: dict[str, Any]) -> dict[str, Any]:
    (directory / "evaluation.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result
