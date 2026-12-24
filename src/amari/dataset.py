"""Stage 1: sequential RGB input with timestamps.

Reads sequences in the TUM RGB-D layout. Depth images and ground-truth poses
are reachable only through functions named ``reference_*``. The online pipeline
never calls those; they exist for offline evaluation and to simulate fog.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from amari_testbench.errors import InputError
from amari_testbench.geometry import quaternions_to_matrices

from .config import DatasetConfig
from .weather import weather_frame

DEPTH_SCALE = 5000.0
MAX_TIME_DIFFERENCE_S = 0.02

# (fx, fy, cx, cy, distortion) as published with the dataset.
CALIBRATIONS = {
    "freiburg1": (517.3, 516.5, 318.6, 255.3, [0.2624, -0.9531, -0.0054, 0.0026, 1.1633]),
    "freiburg2": (520.9, 521.0, 325.1, 249.7, [0.2312, -0.7849, -0.0033, -0.0001, 0.9172]),
    "freiburg3": (535.4, 539.2, 320.1, 247.6, [0.0, 0.0, 0.0, 0.0, 0.0]),
}


@dataclass
class Frame:
    """One preprocessed input image."""

    frame_id: int
    timestamp: float
    image: np.ndarray  # (H, W, 3) uint8 RGB, undistorted; what the SLAM system sees.


class TumSequence:
    """Lazy, sequential access to one TUM RGB-D sequence."""

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config
        self.path = Path(config.path).expanduser()

        if not (self.path / "rgb.txt").is_file():
            raise InputError(f"{self.path}: not a TUM sequence (no rgb.txt); run scripts/download_data.sh")

        family = next((name for name in CALIBRATIONS if name in self.path.name), None)

        if family is None:
            raise InputError(f"{self.path.name}: unknown camera; expected one of {list(CALIBRATIONS)} in the name")

        fx, fy, cx, cy, distortion = CALIBRATIONS[family]
        self.size = (640, 480)  # width, height
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        target = matrix

        if any(distortion):
            # Zoom in just enough that no pixel lies outside the original image.
            # Black corners would otherwise be mapped as if they were surfaces.
            target, _ = cv2.getOptimalNewCameraMatrix(matrix, np.array(distortion), self.size, alpha=0)

        self.intrinsics = np.array([target[0, 0], target[1, 1], target[0, 2], target[1, 2]])
        self._undistort = cv2.initUndistortRectifyMap(
            matrix, np.array(distortion), None, target, self.size, cv2.CV_32FC1
        )

        entries = _read_list(self.path / "rgb.txt")
        stop = None if config.max_frames is None else config.first_frame + config.max_frames * config.stride
        self._entries = entries[config.first_frame : stop : config.stride]

        if not self._entries:
            raise InputError(f"{self.path}: the selected frame range is empty")

        self.timestamps = np.array([float(row[0]) for row in self._entries])
        self._depth_entries = _read_list(self.path / "depth.txt") if (self.path / "depth.txt").is_file() else []
        self._depth_times = np.array([float(row[0]) for row in self._depth_entries])

    @property
    def name(self) -> str:
        """Short sequence name, e.g. ``freiburg1_desk``."""
        return self.path.name.removeprefix("rgbd_dataset_")

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        for index in range(len(self)):
            yield self.frame(index)

    def frame(self, index: int) -> Frame:
        """Load, undistort and, if configured, add weather to one image."""
        image = self.clean_image(index)

        if self.config.condition != "clean":
            depth = self.reference_depth(index) if self.config.condition == "fog" else None
            rendered = weather_frame(
                image.astype(np.float32) / 255, self.config.condition, self.config.weather_seed, index, depth
            )
            image = (rendered * 255).round().astype(np.uint8)

        return Frame(index, float(self.timestamps[index]), image)

    def clean_image(self, index: int) -> np.ndarray:
        """Undistorted image without weather. Reconstructions are scored against it."""
        path = self.path / self._entries[index][1]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image is None:
            raise InputError(f"{path}: cannot read image")

        return cv2.remap(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), *self._undistort, cv2.INTER_LINEAR)

    def reference_depth(self, index: int) -> np.ndarray | None:
        """Sensor depth in metres, 0 where missing. For evaluation only."""
        if not len(self._depth_times):
            return None

        nearest = int(np.abs(self._depth_times - self.timestamps[index]).argmin())

        if abs(self._depth_times[nearest] - self.timestamps[index]) > MAX_TIME_DIFFERENCE_S:
            return None

        path = self.path / self._depth_entries[nearest][1]
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

        if raw is None:
            raise InputError(f"{path}: cannot read depth image")

        # Nearest-neighbour lookup: interpolating depth invents surfaces at edges.
        return cv2.remap(raw.astype(np.float32) / DEPTH_SCALE, *self._undistort, cv2.INTER_NEAREST)

    def reference_trajectory(self) -> np.ndarray:
        """Rows of (timestamp, tx, ty, tz, qx, qy, qz, qw). For evaluation only."""
        path = self.path / "groundtruth.txt"

        if not path.is_file():
            raise InputError(f"{path}: file not found")

        return np.loadtxt(path, comments="#", ndmin=2)

    def reference_poses(self) -> list[np.ndarray | None]:
        """Ground-truth camera-to-world pose per frame, None if there is none nearby."""
        rows = self.reference_trajectory()
        nearest = np.abs(rows[:, 0][None] - self.timestamps[:, None]).argmin(axis=1)
        rotations = quaternions_to_matrices(rows[nearest, 4:8])
        poses: list[np.ndarray | None] = []

        for index, row in enumerate(nearest):
            if abs(rows[row, 0] - self.timestamps[index]) > MAX_TIME_DIFFERENCE_S:
                poses.append(None)
                continue

            pose = np.eye(4)
            pose[:3, :3] = rotations[index]
            pose[:3, 3] = rows[row, 1:4]
            poses.append(pose)

        return poses


def _read_list(path: Path) -> list[list[str]]:
    """Read a TUM index file: ``timestamp filename`` with # comments."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.split() for line in lines if line.strip() and not line.startswith("#")]
