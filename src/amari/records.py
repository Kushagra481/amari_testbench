"""Persistent frontend records: the interface between both passes.

    <run>/manifest.json          configuration, model versions, frame list
    <run>/rgb/000000.png         image as processed by the frontend
    <run>/frames/000000.npz      features, matches, pose, diagnostics
    <run>/depth/000000.npz       network depth, keyframes only

A run is written to ``<run>.partial`` and renamed once complete, so a directory
with the final name always holds a complete run.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from amari_testbench.errors import InputError

FORMAT_VERSION = 1


class RecordWriter:
    """Write one frontend run."""

    def __init__(self, path: Path) -> None:
        self.final = path
        self.path = path.with_name(path.name + ".partial")

        # Leftovers of an interrupted run; the name is reserved for this class.
        if self.path.exists():
            shutil.rmtree(self.path)

        for name in ("rgb", "frames", "depth"):
            (self.path / name).mkdir(parents=True)

        self.frames: list[dict[str, Any]] = []

    def add(self, frame_id: int, timestamp: float, image: np.ndarray, arrays: dict[str, Any],
            depth: np.ndarray | None, summary: dict[str, Any]) -> None:  # fmt: skip
        """Store one frame. ``summary`` goes to the manifest, ``arrays`` to the NPZ file."""
        name = f"{frame_id:06d}"
        # Compression level 1 is much faster than the default and little larger.
        cv2.imwrite(
            str(self.path / "rgb" / f"{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        )  # fmt: skip
        np.savez(self.path / "frames" / f"{name}.npz", **arrays)

        if depth is not None:
            np.savez(self.path / "depth" / f"{name}.npz", depth=depth.astype(np.float16))

        self.frames.append({"frame_id": frame_id, "timestamp": timestamp, **summary})

    def close(self, manifest: dict[str, Any]) -> Path:
        """Write the manifest, validate, and give the run its final name."""
        content = {"format_version": FORMAT_VERSION, **manifest, "frames": self.frames}
        (self.path / "manifest.json").write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
        RecordReader(self.path).validate()

        if self.final.exists():
            shutil.rmtree(self.final)

        self.path.rename(self.final)
        return self.final


class RecordReader:
    """Read a frontend run frame by frame, in temporal order."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser()
        manifest = self.path / "manifest.json"

        if not manifest.is_file():
            raise InputError(f"{self.path}: no manifest.json; not a complete frontend run")

        self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
        version = self.manifest.get("format_version")

        if version != FORMAT_VERSION:
            raise InputError(f"{self.path}: record format {version}, but this code reads {FORMAT_VERSION}")

        self.frames = sorted(self.manifest["frames"], key=lambda frame: frame["timestamp"])
        self.intrinsics = np.array(self.manifest["intrinsics"], float)
        self.size = tuple(self.manifest["image_size"])

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self) -> Iterator[tuple[dict[str, Any], dict[str, np.ndarray]]]:
        """Yield (summary, arrays). Only one frame is in memory at a time."""
        for frame in self.frames:
            yield frame, self.arrays(frame["frame_id"])

    def arrays(self, frame_id: int) -> dict[str, np.ndarray]:
        """Load the arrays of one frame."""
        with np.load(self.path / "frames" / f"{frame_id:06d}.npz", allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def image(self, frame_id: int) -> np.ndarray:
        """Load the RGB image of one frame."""
        path = self.path / "rgb" / f"{frame_id:06d}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image is None:
            raise InputError(f"{path}: cannot read image")

        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def depth(self, frame_id: int) -> np.ndarray:
        """Load the network depth of a keyframe."""
        path = self.path / "depth" / f"{frame_id:06d}.npz"

        if not path.is_file():
            raise InputError(f"{path}: file not found; only keyframes have depth")

        with np.load(path, allow_pickle=False) as data:
            return data["depth"].astype(np.float32)

    def validate(self) -> None:
        """Check the consistency of all records. Raises InputError on the first problem."""
        times = np.array([frame["timestamp"] for frame in self.frames])

        if not len(times):
            raise InputError(f"{self.path}: the run has no frames")
        if (np.diff(times) <= 0).any():
            raise InputError(f"{self.path}: timestamps are not strictly increasing")

        previous_features = 0
        width, height = self.size

        for frame, data in self:
            where = f"{self.path}: frame {frame['frame_id']}"
            count = len(data["pixels"])

            for key in ("source", "landmark_ids", "pose_inliers", "reprojection_errors", "trust", "sigma"):
                if len(data[key]) != count:
                    raise InputError(f"{where}: '{key}' has {len(data[key])} entries for {count} features")

            if len(data["orb_descriptors"]) + len(data["moe_descriptors"]) != count:
                raise InputError(f"{where}: descriptor count does not match the features")
            if len(data["matches"]) != len(data["match_inliers"]):
                raise InputError(f"{where}: matches and inlier flags differ in length")

            matches = data["matches"]

            if len(matches) and (matches.min() < 0 or (matches.max(axis=0) >= [previous_features, count]).any()):
                raise InputError(f"{where}: a match refers to a feature that does not exist")
            if count and ((data["pixels"] < -1).any() or (data["pixels"] > [width, height]).any()):
                raise InputError(f"{where}: a keypoint lies outside the image")

            for pose in [data["pose"], data["predicted_pose"], *data["revised_poses"]]:
                rotation = pose[:3, :3]

                if not np.isfinite(pose).all() or np.abs(rotation @ rotation.T - np.eye(3)).max() > 1e-6:
                    raise InputError(f"{where}: invalid pose")

            if not (self.path / "rgb" / f"{frame['frame_id']:06d}.png").is_file():
                raise InputError(f"{where}: image is missing")
            if frame["is_keyframe"] and not (self.path / "depth" / f"{frame['frame_id']:06d}.npz").is_file():
                raise InputError(f"{where}: keyframe depth is missing")

            previous_features = count
