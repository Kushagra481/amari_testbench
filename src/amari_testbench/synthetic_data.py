"""Generate small synthetic runs that exercise the whole testbench.

IMPORTANT: the policy profiles below are invented. They produce visibly
different runs so that the tooling can be tested, and they say nothing about
how any real memory-management policy performs. Every generated run is marked
``synthetic: true``, and that mark is carried into plots, Rerun and MLflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
import yaml

from .config import BASELINE_POLICY, POLICIES
from .geometry import make_transform, matrices_to_quaternions, rotation_from_vector, transform_points
from .ingestion.pointcloud_loader import make_point_cloud
from .ingestion.trajectory_loader import POSE_COLUMNS

DATASET = "SYNTHETIC"
SEQUENCE = "room_loop"

FRAME_RATE_HZ = 30.0
KEYFRAME_INTERVAL = 5
MEMORY_BUDGET_MB = 700.0

GPU_BASE_MB = 400.0
# 59 float32 parameters per Gaussian, held three times: value and two Adam moments.
GPU_MB_PER_GAUSSIAN = 59 * 4 * 3 / 1024**2
ARCHIVE_MB_PER_GAUSSIAN = 59 * 4 / 1024**2
FINAL_GAUSSIANS = 900_000

# The estimated world is moved by this known transform, so a correct alignment
# must recover its inverse.
T_EST_GT = make_transform(rotation_from_vector(np.array([0.3, -0.5, 1.1])), np.array([2.0, -1.0, 0.5]))


@dataclass(frozen=True)
class PolicyProfile:
    """Invented characteristics of one policy."""

    drift_m: float  # Typical trajectory error.
    surface_noise_m: float  # Noise of reconstructed points.
    coverage: float  # Fraction of the scene that is reconstructed.
    manager_ms: float  # Mean memory-manager latency.
    information_kept: float  # Fraction of observations surviving an operation.
    compression: float | None  # Archive compression factor; None = Gaussians are deleted.


PROFILES = {
    "no_pruning": PolicyProfile(0.008, 0.004, 1.00, 0.0, 1.00, None),
    "fifo": PolicyProfile(0.024, 0.007, 0.70, 0.4, 0.55, None),
    "opacity": PolicyProfile(0.017, 0.006, 0.85, 0.9, 0.70, None),
    "geometry_based": PolicyProfile(0.014, 0.005, 0.90, 2.2, 0.80, 2.0),
    "information_aware": PolicyProfile(0.011, 0.005, 0.95, 3.5, 0.92, 4.0),
}


def generate_suite(directory: Path, repetitions: int = 3, frames: int = 200, seed: int = 0) -> list[Path]:
    """Generate several repetitions of every policy on one shared sequence."""
    return [
        generate_run(directory / f"{policy}_run_{repetition:03d}", policy, repetition, frames, seed)
        for policy in POLICIES
        for repetition in range(1, repetitions + 1)
    ]


def generate_run(directory: Path, policy: str, repetition: int = 1, frames: int = 200, seed: int = 0) -> Path:
    """Write one complete run directory.

    Ground truth depends on ``seed`` only, so it is identical for all policies
    and repetitions. Measurement noise depends on all three.
    """
    profile = PROFILES[policy]
    scene_rng = np.random.default_rng([seed, 0])
    noise_rng = np.random.default_rng([seed, 1 + POLICIES.index(policy), repetition])
    directory.mkdir(parents=True, exist_ok=True)

    timestamps = 1000.0 + np.arange(frames) / FRAME_RATE_HZ
    positions, rotations = _camera_path(frames)
    points, normals = _scene(scene_rng)

    _write_trajectory(directory / "trajectory_gt.csv", timestamps, positions, rotations)
    _write_estimate(directory / "trajectory_est.csv", timestamps, positions, rotations, profile, noise_rng)

    before, after = _information(frames, profile, noise_rng)
    np.savez_compressed(directory / "information.npz", timestamps=timestamps, before=before, after=after)

    table = _frame_metrics(timestamps, profile, policy, noise_rng)
    table["info_logdet_before"] = np.linalg.slogdet(before)[1]
    table["info_logdet_after"] = np.linalg.slogdet(after)[1]
    table["info_state_dim"] = before.shape[1]
    table.to_csv(directory / "metrics.csv", index=False, float_format="%.9g")

    _write_clouds(directory, points, normals, profile, noise_rng)

    # Stages overlap in a real system; a 15 % overlap is assumed here.
    stage_seconds = table[["tracking_ms", "mapping_ms", "memory_ms"]].sum().sum() / 1000.0
    _write_metadata(directory, policy, profile, repetition, seed, wall_time_s=0.85 * stage_seconds)
    return directory


def _camera_path(frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Orbit the scene with some vertical motion, always looking at its centre."""
    angle = np.linspace(0.0, 1.8 * np.pi, frames)
    positions = np.stack([1.6 * np.cos(angle), 1.2 * np.sin(angle), 0.9 + 0.15 * np.sin(3 * angle)], axis=1)

    # Camera axes: x right, y down, z forward (OpenCV convention).
    forward = np.array([0.0, 0.0, 0.3]) - positions
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = np.cross(forward, right)
    return positions, np.stack([right, down, forward], axis=2)


def _scene(rng: np.random.Generator, count: int = 20_000) -> tuple[np.ndarray, np.ndarray]:
    """Sample a floor, two walls and a sphere uniformly by area, with exact normals."""
    radius = 0.3
    areas = np.array([4.0, 2.0, 2.0, 4 * np.pi * radius**2])
    floor, wall_x, wall_y, sphere = (count * areas / areas.sum()).astype(int)

    def plane(samples: int, axis: int, offset: float, spans: list[tuple[float, float]]) -> np.ndarray:
        # Insert the constant coordinate of an axis-aligned plane.
        free = np.stack([rng.uniform(low, high, samples) for low, high in spans], axis=1)
        return np.insert(free, axis, offset, axis=1)

    directions = rng.normal(size=(sphere, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    points = [
        plane(floor, 2, 0.0, [(-1, 1), (-1, 1)]),
        plane(wall_x, 0, -1.0, [(-1, 1), (0, 1)]),
        plane(wall_y, 1, 1.0, [(-1, 1), (0, 1)]),
        directions * radius + [0.0, 0.0, 0.5],
    ]
    normals = [
        np.tile([0.0, 0.0, 1.0], (floor, 1)),
        np.tile([1.0, 0.0, 0.0], (wall_x, 1)),
        np.tile([0.0, -1.0, 0.0], (wall_y, 1)),
        directions,
    ]
    return np.concatenate(points), np.concatenate(normals)


def _smooth_noise(rng: np.random.Generator, frames: int, scale: float) -> np.ndarray:
    """Return (frames, 3) slowly varying noise with standard deviation ``scale``."""
    knots = np.arange(0, frames + 20, 20)
    values = rng.normal(size=(len(knots), 3))
    curve = np.stack([np.interp(np.arange(frames), knots, values[:, axis]) for axis in range(3)], axis=1)
    return scale * curve / curve.std()


def _write_estimate(
    path: Path,
    timestamps: np.ndarray,
    positions: np.ndarray,
    rotations: np.ndarray,
    profile: PolicyProfile,
    rng: np.random.Generator,
) -> None:
    """Perturb the true poses, then express them in the estimated world frame."""
    frames = len(timestamps)
    noisy_positions = positions + _smooth_noise(rng, frames, profile.drift_m)

    # 0.5 rad of rotation error per metre of drift, i.e. a few tenths of a degree.
    rotation_noise = _smooth_noise(rng, frames, 0.5 * profile.drift_m)
    noisy_rotations = rotations @ np.stack([rotation_from_vector(vector) for vector in rotation_noise])

    _write_trajectory(
        path,
        # Timestamp jitter makes sure association is actually exercised.
        timestamps + rng.uniform(-0.002, 0.002, frames),
        transform_points(T_EST_GT, noisy_positions),
        T_EST_GT[:3, :3] @ noisy_rotations,
    )


def _write_trajectory(path: Path, timestamps: np.ndarray, positions: np.ndarray, rotations: np.ndarray) -> None:
    values = np.column_stack([timestamps, positions, matrices_to_quaternions(rotations)])
    pd.DataFrame(values, columns=POSE_COLUMNS).to_csv(path, index=False, float_format="%.9f")


def _information(frames: int, profile: PolicyProfile, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Build 6x6 camera-pose information before and after dropping landmarks.

    Landmarks are known exactly here, so their observations are independent
    given the pose and may be summed. That is a property of this toy model and
    NOT of Gaussian SLAM, where map and poses are estimated jointly.

    Both matrices use the same linearization point, and the prior fixes the
    gauge, so they satisfy the declaration written to run.yaml.
    """
    landmarks = 300
    sigma_m = 0.01
    prior = np.eye(6)
    before, after = np.empty((frames, 6, 6)), np.empty((frames, 6, 6))

    for frame in range(frames):
        x, y, z = rng.uniform([-1, -0.7, 0.5], [1, 0.7, 2.5], size=(landmarks, 3)).T
        zero = np.zeros(landmarks)

        # Jacobian of an observed 3D point w.r.t. the pose: [I, -skew(p)].
        minus_skew = np.stack([zero, z, -y, -z, zero, x, y, -x, zero], axis=1).reshape(-1, 3, 3)
        jacobian = np.concatenate([np.tile(np.eye(3), (landmarks, 1, 1)), minus_skew], axis=2) / sigma_m
        contribution = jacobian.transpose(0, 2, 1) @ jacobian

        kept = rng.random(landmarks) < profile.information_kept
        before[frame] = prior + contribution.sum(axis=0)
        after[frame] = prior + contribution[kept].sum(axis=0)

    return before, after


def _frame_metrics(
    timestamps: np.ndarray, profile: PolicyProfile, policy: str, rng: np.random.Generator
) -> pd.DataFrame:
    """Simulate counts, memory and latencies for a map that grows with exploration."""
    frames = len(timestamps)
    progress = np.linspace(0.0, 1.0, frames)
    created = FINAL_GAUSSIANS * (0.08 + 0.92 * progress**0.8)

    if policy == BASELINE_POLICY:
        active = created
    else:
        # Managed policies hold the active set just below the budget.
        limit = 0.97 * (MEMORY_BUDGET_MB - GPU_BASE_MB) / GPU_MB_PER_GAUSSIAN
        active = np.minimum(created, limit * (1 - 0.02 * rng.random(frames)))

    archived = np.zeros(frames) if profile.compression is None else created - active
    archive_raw = archived * ARCHIVE_MB_PER_GAUSSIAN

    # Mapping runs on keyframes only. The other frames stay empty, not zero.
    mapping = (45.0 + 60.0 * active / FINAL_GAUSSIANS) * rng.normal(1.0, 0.06, frames)
    mapping[np.arange(frames) % KEYFRAME_INTERVAL != 0] = np.nan

    return pd.DataFrame(
        {
            "frame": np.arange(frames),
            "timestamp": timestamps,
            "tracking_ms": (14.0 + 16.0 * active / FINAL_GAUSSIANS) * rng.normal(1.0, 0.05, frames),
            "mapping_ms": mapping,
            "memory_ms": profile.manager_ms * rng.uniform(0.7, 1.3, frames),
            "active_gaussians": active.round(),
            "archived_gaussians": archived.round(),
            "gpu_mem_mb": GPU_BASE_MB + active * GPU_MB_PER_GAUSSIAN,
            "cpu_archive_mb": archive_raw / (profile.compression or 1.0),
            "cpu_archive_raw_mb": archive_raw,
        }
    )


def _write_clouds(
    directory: Path, points: np.ndarray, normals: np.ndarray, profile: PolicyProfile, rng: np.random.Generator
) -> None:
    """Write ground truth, plus a noisy and incomplete map in the estimated world."""
    # Remove a contiguous region: real pruning leaves holes, not thinner sampling.
    order = np.argsort(np.linalg.norm(points - [1.0, -1.0, 0.0], axis=1))
    kept = points[order[int((1 - profile.coverage) * len(points)) :]]
    noisy = transform_points(T_EST_GT, kept + rng.normal(scale=profile.surface_noise_m, size=kept.shape))

    clouds = {
        "ground_truth.ply": make_point_cloud(points, normals),
        "reconstruction.ply": make_point_cloud(noisy),
        "gaussians.ply": make_point_cloud(noisy[::4]),
    }

    for name, cloud in clouds.items():
        if not o3d.io.write_point_cloud(str(directory / name), cloud):
            raise OSError(f"cannot write {directory / name}")


def _write_metadata(
    directory: Path, policy: str, profile: PolicyProfile, repetition: int, seed: int, wall_time_s: float
) -> None:
    compression = {} if profile.compression is None else {"method": "synthetic", "factor": profile.compression}
    managed = policy != BASELINE_POLICY

    metadata = {
        "synthetic": True,
        "repetition": repetition,
        "seed": seed,
        "wall_time_s": round(float(wall_time_s), 6),
        "reconstruction_frame": "estimated_world",
        "experiment": {
            "dataset": DATASET,
            "sequence": SEQUENCE,
            "policy": policy,
            "memory_budget_mb": MEMORY_BUDGET_MB if managed else None,
            "pruning_threshold": 0.05 if managed else None,
            "merge_threshold": 0.01 if managed else None,
            "compression": compression,
            "slam": {"keyframe_interval": KEYFRAME_INTERVAL, "frame_rate_hz": FRAME_RATE_HZ},
        },
        "information": {
            "state_dim": 6,
            "same_state": True,
            "same_linearization_point": True,
            "same_gauge": True,
            "gauge_dim": 0,
        },
    }
    (directory / "run.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
