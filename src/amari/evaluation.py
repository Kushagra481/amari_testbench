"""Offline evaluation against ground truth.

This is the only module, apart from the viewer's optional reference overlay,
that reads reference poses or sensor depth. It runs after both passes and
writes ``evaluation.json`` next to their outputs.

Names end in their unit. Image quality ("rendering") and depth ("depth") are kept
apart: a map can look right with wrong geometry, and the reverse.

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
RPE_FRAMES = 30  # One second at 30 Hz: long enough to show drift, not just jitter.
MIN_ALPHA = 0.5  # Rendered depth counts only where the map covers the pixel.

# Stored with every evaluation. Increase it when metrics change, so that stored
# evaluations are repeated.
EVALUATION_VERSION = "2"


def _aligned(sequence: TumSequence, timestamps: np.ndarray, poses: np.ndarray):
    """Associate and align an estimate. Returns (reference, estimate, rigid estimate, similarity)."""
    from evo.core import sync
    from evo.core.trajectory import PoseTrajectory3D

    rows = sequence.reference_trajectory()
    reference = PoseTrajectory3D(rows[:, 1:4], rows[:, [7, 4, 5, 6]], rows[:, 0])
    estimate = PoseTrajectory3D(poses_se3=list(poses), timestamps=np.asarray(timestamps))
    reference, estimate = sync.associate_trajectories(reference, estimate, max_diff=MAX_TIME_DIFFERENCE_S)

    rigid = copy.deepcopy(estimate)
    rigid.align(reference)
    return reference, estimate, rigid, estimate.align(reference, correct_scale=True)


def _relative_error(reference, estimate, relation):
    from evo.core import metrics

    result = metrics.RPE(relation, delta=RPE_FRAMES, delta_unit=metrics.Unit.frames, all_pairs=True)
    result.process_data((reference, estimate))
    return result


def evaluate_trajectory(sequence: TumSequence, timestamps: np.ndarray, poses: np.ndarray) -> dict[str, Any]:
    """ATE and RPE of camera-to-world poses, computed with evo."""
    from evo.core import metrics

    reference, estimate, rigid, (rotation, translation, scale) = _aligned(sequence, timestamps, poses)

    def ape(trajectory) -> metrics.APE:
        result = metrics.APE(metrics.PoseRelation.translation_part)
        result.process_data((reference, trajectory))
        return result

    def rpe(relation: metrics.PoseRelation) -> float:
        return float(_relative_error(reference, estimate, relation).get_statistic(metrics.StatisticsType.rmse))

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


def relative_errors(sequence: TumSequence, timestamps: np.ndarray, poses: np.ndarray) -> pd.DataFrame:
    """Drift over the second before each frame. NaN where no such pair exists."""
    from evo.core import metrics

    reference, estimate, _, _ = _aligned(sequence, timestamps, poses)
    rows = np.searchsorted(timestamps, estimate.timestamps)
    table = pd.DataFrame(np.nan, index=range(len(timestamps)), columns=["rpe_translation_m", "rpe_rotation_deg"])

    for name, relation in zip(table, (metrics.PoseRelation.translation_part, metrics.PoseRelation.rotation_angle_deg)):
        result = _relative_error(reference, estimate, relation)
        table.loc[rows[result.delta_ids], name] = result.error

    return table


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
    router, residuals = [], []

    for _, arrays in records:
        poses.append(arrays["pose"])
        matches += len(arrays["matches"])
        inliers += int(arrays["match_inliers"].sum())
        residuals.append(arrays["reprojection_errors"][arrays["pose_inliers"]])

        for index, name in enumerate(supporters):
            supporters[name] += int((arrays["pose_inliers"] & (arrays["source"] == index)).sum())

        if "moe_router" in arrays:
            router.append(arrays["moe_router"])

    result = {
        "trajectory": evaluate_trajectory(sequence, summary["timestamp"].to_numpy(), np.array(poses)),
        "tracking": {
            "frames": len(records),
            **tracking_statistics(summary["status"]),
            "keyframes": int(summary["is_keyframe"].sum()),
            "match_inlier_ratio": inliers / max(matches, 1),
            "mean_pose_inliers": float(summary["pose_inliers"].mean()),
            "mean_orb_pose_inliers": supporters["orb"] / len(records),
            "mean_moe_pose_inliers": supporters["moe"] / len(records),
        },
        "reprojection": reprojection_statistics(np.concatenate(residuals)),
        "runtime": {f"mean_{key}": value for key, value in records.manifest["mean_timings_ms"].items()},
        "performance": performance(len(records), records.manifest["wall_time_s"]),
    }

    if router:
        from .moe.model import ROUTE_NAMES

        # Internal diagnostics: which experts were chosen, and how often.
        chosen = np.argmax(router, axis=1)
        result["diagnostics"] = {f"router_{name}": float((chosen == i).mean()) for i, name in enumerate(ROUTE_NAMES)}

    return _write(directory, result)


def tracking_statistics(status: pd.Series) -> dict[str, float]:
    """Success rate, and how often tracking was lost and resumed.

    A loss is an uninterrupted series of frames whose pose could only be
    predicted. It is recovered when a later frame is tracked again. The tracker
    does that by continuing from the predicted pose; it does not relocalize.
    """
    lost = (status == "predicted").to_numpy()
    changes = np.diff(np.concatenate([[False], lost]).astype(int))

    return {
        "tracked_fraction": float((~lost).mean()),
        "losses": int((changes == 1).sum()),
        "recoveries": int((changes == -1).sum()),
    }


def reprojection_statistics(residuals: np.ndarray) -> dict[str, float]:
    """Distance in pixels between features and their projected landmarks.

    Only for the inliers of the pose. Their error is limited by the inlier
    threshold, so it measures precision and does not reveal failures.
    """
    if not len(residuals):
        return {name: float("nan") for name in ("rmse_px", "mean_px", "median_px", "p95_px")}

    return {
        "rmse_px": float(np.sqrt(np.mean(np.square(residuals, dtype=np.float64)))),
        "mean_px": float(np.mean(residuals)),
        "median_px": float(np.median(residuals)),
        "p95_px": float(np.percentile(residuals, 95)),
    }


def performance(frames: int, frontend_s: float, backend_s: float | None = None) -> dict[str, float]:
    """Execution times, and offline throughput: frames divided by computing time.

    The passes run one after the other, so end to end is their sum. Loading the
    networks, evaluation and visualization are not included.
    """
    result = {"frontend_time_s": frontend_s, "frontend_offline_fps": frames / frontend_s}

    if backend_s is not None:
        total = frontend_s + backend_s
        result |= {
            "backend_time_s": backend_s,
            "backend_offline_fps": frames / backend_s,
            "end_to_end_time_s": total,
            "end_to_end_offline_fps": frames / total,
        }

    return result


def evaluate_backend(directory: Path, frontend: Path) -> dict[str, Any]:
    """Score a backend run: rendering, depth, geometry, memory, runtime, planning."""
    records = RecordReader(frontend)
    sequence = _sequence(records)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    timeline = pd.read_csv(directory / "timeline.csv")

    with np.load(directory / "poses.npz") as data:
        # The map lives in the frame of the revised poses, so align with those.
        trajectory = evaluate_trajectory(sequence, timeline["timestamp"].to_numpy(), data["final"])

    transform = np.array(trajectory["reference_from_map"])
    reference = cKDTree(reference_cloud(sequence, directory.parents[2] / "reference"))
    views = _evaluate_views(directory, sequence, manifest["withheld_frames"], trajectory["scale_factor"])
    views.to_csv(directory / "views.csv", index=False)
    storage = timeline["map_gpu_mb"] + timeline["map_cpu_mb"]

    result = {
        "trajectory_after_revision": trajectory,
        "rendering": {"withheld_frames": len(views), **_summary(views, ("psnr_db", "ssim", "lpips"))},
        "depth": _summary(views, ("rmse_m", "coverage")),
        "geometry": _evaluate_geometry(directory, transform, reference),
        "planning": _evaluate_planning(directory, manifest, transform, reference),
        "memory": {
            "map_final_mb": float(storage.iloc[-1]),
            "map_peak_mb": float(storage.max()),
            **_statistics(timeline["mapping_ms"], "map_update", "ms"),
            **_statistics(timeline["retrieval_ms"], "map_retrieval", "ms"),
        },
        "runtime": {"mean_render_ms": float(timeline["render_ms"].mean())},
        "performance": performance(len(records), records.manifest["wall_time_s"], manifest["wall_time_s"]),
    }
    result |= _compare_with_unpruned(directory, manifest, result)
    return _write(directory, result)


def is_current(directory: Path) -> bool:
    """Whether the stored evaluation can be reused."""
    path = directory / "evaluation.json"

    if not path.is_file():
        return False

    stored = json.loads(path.read_text(encoding="utf-8"))

    if stored.get("version") != EVALUATION_VERSION:
        return False

    if "memory" not in stored or "degradation" in stored:
        return True

    # The comparison is missing because the unpruned run did not exist. Does it now?
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return not (unpruned_run(directory, manifest) / "evaluation.json").is_file()


def unpruned_run(directory: Path, manifest: dict[str, Any]) -> Path:
    """Directory of the run that differs only in keeping all Gaussians, in a flat map."""
    from .backend.pipeline import CODE
    from .config import config_from_dict, fingerprint

    mapping = {**manifest["config"]["mapping"], "storage": "flat", "policy": "no_pruning", "max_gaussians": None}
    settings = config_from_dict({"backend": {**manifest["config"], "mapping": mapping}}).backend
    return directory.with_name(f"{manifest['label']}_{fingerprint(settings, code=CODE)}")


def _compare_with_unpruned(directory: Path, manifest: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Compression, and what it costs. Empty if the unpruned run has not been computed."""
    path = unpruned_run(directory, manifest)

    if path == directory:
        reference = result
    elif (path / "evaluation.json").is_file():
        reference = json.loads((path / "evaluation.json").read_text(encoding="utf-8"))
    else:
        return {}

    if "map_final_mb" not in reference["memory"]:
        return {}

    def change(section: str, name: str) -> float:
        return result[section][name] - reference[section][name]

    memory = {
        **result["memory"],
        "compression_ratio": reference["memory"]["map_final_mb"] / max(result["memory"]["map_final_mb"], 1e-12),
    }
    # This run minus the unpruned one. Poses come from the frontend, which does
    # not use the map, so the localization entries are zero by construction.
    degradation = {
        **{f"{name}_change": change("trajectory_after_revision", name)
           for name in ("ate_rmse_m", "rpe_translation_m", "rpe_rotation_deg")},
        **{f"{name}_change": change("rendering", name) for name in ("psnr_db", "ssim", "lpips")},
        "depth_rmse_m_change": change("depth", "rmse_m"),
    }  # fmt: skip
    return {"memory": memory, "degradation": degradation}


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


def _evaluate_views(directory: Path, sequence: TumSequence, frames: list[int], scale: float) -> pd.DataFrame:
    """Compare renders of withheld frames with clean images and sensor depth.

    One row per frame. "online" renders are made right after the frame arrives,
    the others, without suffix, after the last frame.
    """
    import cv2
    import lpips
    import torch
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    network = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    rows = []

    for frame_id in frames:
        row: dict[str, float] = {"frame_id": frame_id}
        clean, sensor = sequence.clean_image(frame_id), sequence.reference_depth(frame_id)

        for stage, suffix in (("online", "_online"), ("final", "")):
            path = directory / "views" / f"{frame_id:06d}_{stage}.png"
            rendered = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            target = cv2.resize(clean, rendered.shape[1::-1], interpolation=cv2.INTER_AREA)
            row[f"psnr_db{suffix}"] = peak_signal_noise_ratio(target, rendered, data_range=255)
            row[f"ssim{suffix}"] = structural_similarity(
                target, rendered, channel_axis=2, data_range=255, gaussian_weights=True, sigma=1.5,
                use_sample_covariance=False,
            )  # fmt: skip

            with torch.no_grad():
                a, b = (torch.from_numpy(x).permute(2, 0, 1)[None].cuda() / 127.5 - 1 for x in (target, rendered))
                row[f"lpips{suffix}"] = float(network(a, b))

            with np.load(path.with_suffix(".npz")) as data:
                errors = depth_error(data["depth"], data["alpha"], sensor, scale)

            row[f"rmse_m{suffix}"], row[f"coverage{suffix}"] = errors

        rows.append(row)

    names = [f"{name}{suffix}" for suffix in ("_online", "") for name in ("psnr_db", "ssim", "lpips", "rmse_m", "coverage")]
    return pd.DataFrame(rows, columns=["frame_id", *names])


def depth_error(depth: np.ndarray, alpha: np.ndarray, sensor: np.ndarray | None, scale: float) -> tuple[float, float]:
    """RMSE of rendered depth against the sensor in metres, and the share of pixels compared.

    The one scale factor of the trajectory is applied. Fitting a scale per image
    would hide errors of the map.
    """
    import cv2

    if sensor is None:
        return float("nan"), float("nan")

    sensor = cv2.resize(sensor, depth.shape[::-1], interpolation=cv2.INTER_NEAREST)
    measured = (sensor > 0.3) & (sensor < REFERENCE_RANGE_M)
    compared = measured & (alpha > MIN_ALPHA)

    if not compared.any():
        return float("nan"), 0.0

    difference = scale * depth[compared].astype(np.float64) - sensor[compared]
    return float(np.sqrt(np.mean(difference**2))), float(compared.sum() / measured.sum())


def _summary(views: pd.DataFrame, names: tuple[str, ...]) -> dict[str, float]:
    """Mean over the withheld frames, plus the median and the worst tenth of the final renders."""
    result = {f"{name}{suffix}": float(views[f"{name}{suffix}"].mean()) for name in names for suffix in ("", "_online")}

    for name in names:
        worst = 90 if name in ("lpips", "rmse_m") else 10
        values = views[name].dropna()
        result[f"{name}_median"] = float(values.median())
        result[f"{name}_p{worst}"] = float(np.percentile(values, worst)) if len(values) else float("nan")

    return result


def _statistics(values: pd.Series, name: str, unit: str) -> dict[str, float]:
    """Mean, median and 95th percentile, NaN if nothing was measured."""
    values = values.dropna()
    return {
        f"{name}_mean_{unit}": float(values.mean()),
        f"{name}_median_{unit}": float(values.median()),
        f"{name}_p95_{unit}": float(np.percentile(values, 95)) if len(values) else float("nan"),
    }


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
    result = {"version": EVALUATION_VERSION, **result}
    (directory / "evaluation.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result
