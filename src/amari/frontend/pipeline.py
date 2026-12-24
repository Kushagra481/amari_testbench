"""First pass: run the frontend over a sequence and persist all outputs."""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from ..config import AmariConfig, fingerprint
from ..dataset import TumSequence
from ..records import FORMAT_VERSION, RecordReader, RecordWriter
from .depth import DepthEstimator
from .features import Features, MoeExtractor, OrbExtractor, fuse
from .tracker import Tracker, TrackResult


# Source files that determine the records.
CODE = (
    "src/amari/frontend/*.py", "src/amari/moe/model.py", "src/amari/dataset.py", "src/amari/weather.py",
    "src/amari/poses.py", "cpp/*",
)  # fmt: skip


def frontend_directory(config: AmariConfig) -> Path:
    """Directory of the run. Its name changes whenever a frontend setting does."""
    sequence = Path(config.dataset.path).name.removeprefix("rgbd_dataset_")
    name = f"{sequence}_{config.dataset.condition}_{config.frontend.features}_{_identity(config)}"
    return Path(config.runs_dir).expanduser() / "frontend" / name


def run_frontend(config: AmariConfig, force: bool = False) -> Path:
    """Process the sequence, or return the stored run if it already exists."""
    directory = frontend_directory(config)

    if directory.is_dir() and not force:
        RecordReader(directory).validate()
        print(f"frontend: reusing {directory}")
        return directory

    import torch

    settings = config.frontend
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    torch.cuda.reset_peak_memory_stats()

    sequence = TumSequence(config.dataset)
    use_orb, use_moe = "orb" in settings.features, "moe" in settings.features
    orb = OrbExtractor(settings.orb_features) if use_orb else None
    moe = MoeExtractor(Path(settings.moe_checkpoint).expanduser(), settings.moe_features) if use_moe else None
    depth = DepthEstimator(settings.depth_model)
    tracker = Tracker(settings, sequence.intrinsics, sequence.size, depth)
    writer = RecordWriter(directory)
    timings: dict[str, list[float]] = defaultdict(list)
    started = time.perf_counter()

    for frame in sequence:
        begin = time.perf_counter()
        gray = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
        orb_features = orb(gray) if orb else None
        after_orb = time.perf_counter()
        moe_features = moe(frame.image, gray) if moe else None
        features = fuse(orb_features, moe_features, sequence.size)
        after_moe = time.perf_counter()
        result = tracker.process(frame.frame_id, frame.image, features)
        end = time.perf_counter()

        milliseconds = {
            "orb_ms": 1e3 * (after_orb - begin),
            "moe_ms": 1e3 * (after_moe - after_orb),
            "tracking_ms": 1e3 * (end - after_moe),
        }

        for key, value in milliseconds.items():
            timings[key].append(value)

        writer.add(
            frame.frame_id, frame.timestamp, frame.image, _arrays(features, result), result.depth,
            {
                "status": result.status,
                "is_keyframe": result.is_keyframe,
                "features": len(features),
                "pose_inliers": int(result.pose_inliers.sum()),
                **{key: round(value, 3) for key, value in milliseconds.items()},
            },
        )  # fmt: skip

        if frame.frame_id % 100 == 0:
            print(f"frontend: frame {frame.frame_id}/{len(sequence)}, {result.pose_inliers.sum()} inliers", flush=True)

    # Final keyframe poses, after all revisions. Offline information: the
    # backend must not use it, because it depends on later frames.
    final = {keyframe.frame_id: np.linalg.inv(keyframe.T_cw).tolist() for keyframe in tracker.keyframes}

    return writer.close(
        {
            "sequence": sequence.name,
            "condition": config.dataset.condition,
            "identity": _identity(config),
            "config": {"dataset": asdict(config.dataset), "frontend": asdict(settings)},
            "intrinsics": sequence.intrinsics.tolist(),
            "image_size": list(sequence.size),
            "models": {
                "moe_sha256": _sha256(Path(settings.moe_checkpoint).expanduser()) if use_moe else None,
                "depth_model": settings.depth_model,
                "depth_revision": depth.revision,
            },
            "versions": {name: version(name) for name in ("torch", "opencv-python-headless", "numpy")},
            "wall_time_s": round(time.perf_counter() - started, 2),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "mean_timings_ms": {key: round(float(np.mean(value)), 2) for key, value in timings.items()},
            "final_keyframe_poses": final,
        }
    )


def _arrays(features: Features, result: TrackResult) -> dict[str, np.ndarray]:
    """Collect the per-frame arrays in the stored layout."""
    arrays = {
        "pixels": features.pixels,
        "source": features.source,
        "sigma": features.sigma,
        "trust": features.trust,
        "orb_descriptors": features.orb_descriptors,
        "moe_descriptors": features.moe_descriptors,
        "matches": result.matches.astype(np.int32),
        "match_inliers": result.match_inliers,
        "landmark_ids": result.landmark_ids,
        "pose_inliers": result.pose_inliers,
        "reprojection_errors": result.reprojection_errors.astype(np.float32),
        "pose": result.pose,
        "predicted_pose": result.predicted_pose,
        "velocity": result.velocity,
        "information": result.information,
        "median_depth": np.float64(result.median_depth),
        "revised_frames": np.array(result.revised_frames, np.int64),
        "revised_poses": np.array(result.revised_poses, np.float64).reshape(-1, 4, 4),
    }

    if features.moe is not None:
        arrays["moe_router"] = features.moe.router.astype(np.float32)
        arrays["moe_trust"] = features.moe.trust.astype(np.float16)

    return arrays


def _identity(config: AmariConfig) -> str:
    """Fingerprint of everything that determines the records."""
    text = f"{FORMAT_VERSION}:{fingerprint(config.dataset, config.frontend, code=CODE)}"

    if "moe" in config.frontend.features:
        checkpoint = Path(config.frontend.moe_checkpoint).expanduser()
        text += _sha256(checkpoint) if checkpoint.is_file() else "missing"

    return hashlib.sha256(text.encode()).hexdigest()[:10]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
