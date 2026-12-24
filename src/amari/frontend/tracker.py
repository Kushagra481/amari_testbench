"""Stages 3 and 4: landmark tracking and pose estimation.

Per frame: predict the pose with a constant-velocity model, associate features
with landmarks, solve the pose by RANSAC PnP, refine it, update the motion
model. Selected frames become keyframes. Those create landmarks and trigger a
local bundle adjustment over the most recent keyframes.

Everything is causal: the pose of a frame depends on that frame and earlier
ones only. Bundle adjustment later revises poses of past keyframes. Revisions
are reported separately and never overwrite the online estimate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import FrontendConfig
from ..poses import backproject, invert, project, rotation_angle_deg
from .features import MOE_DIM, ORB, Features
from .matching import epipolar_inliers, match_frames, match_projected

# Depth range in which the depth network is trusted.
MIN_DEPTH_M, MAX_DEPTH_M = 0.15, 8.0

# Larger motion between two frames (1/30 s apart, or a few times that) is
# physically implausible for a hand-held camera and indicates a wrong solution.
MAX_STEP_M, MAX_STEP_DEG = 0.35, 25.0


@dataclass
class TrackResult:
    """Everything the frontend knows about one frame."""

    pose: np.ndarray  # T_wc, online estimate
    predicted_pose: np.ndarray  # T_wc from the motion model
    velocity: np.ndarray  # Frame-to-frame motion after the update
    status: str  # "initialized", "tracked" or "predicted" (tracking failed)
    matches: np.ndarray  # (M, 2) indices into previous and current features
    match_inliers: np.ndarray  # (M,) bool, RANSAC result
    landmark_ids: np.ndarray  # (N,) landmark per feature, -1 if none
    pose_inliers: np.ndarray  # (N,) bool, features that support the pose
    reprojection_errors: np.ndarray  # (N,) pixels, NaN without landmark
    information: np.ndarray  # (6, 6) pose information
    median_depth: float
    is_keyframe: bool = False
    depth: np.ndarray | None = None  # (H, W) scaled depth, keyframes only
    revised_frames: list[int] = field(default_factory=list)
    revised_poses: list[np.ndarray] = field(default_factory=list)


@dataclass
class Keyframe:
    """What bundle adjustment needs to remember of a keyframe."""

    frame_id: int
    T_cw: np.ndarray
    landmark_ids: np.ndarray
    pixels: np.ndarray
    weights: np.ndarray
    prior_depth: np.ndarray


class LandmarkMap:
    """Landmarks in growing arrays. Ids are row numbers and never reused."""

    def __init__(self) -> None:
        self.positions = np.empty((0, 3))
        self.source = np.empty(0, np.uint8)
        self.orb = np.empty((0, 32), np.uint8)
        self.moe = np.empty((0, MOE_DIM), np.float16)
        self.alive = np.empty(0, bool)

    def __len__(self) -> int:
        return len(self.positions)

    def add(self, positions: np.ndarray, features: Features, rows: np.ndarray) -> np.ndarray:
        """Create one landmark per feature row and return the new ids."""
        first, count = len(self), len(rows)
        self.positions = np.concatenate([self.positions, positions])
        self.source = np.concatenate([self.source, features.source[rows]])
        self.orb = np.concatenate([self.orb, np.zeros((count, 32), np.uint8)])
        self.moe = np.concatenate([self.moe, np.zeros((count, MOE_DIM), np.float16)])
        self.alive = np.concatenate([self.alive, np.ones(count, bool)])
        ids = np.arange(first, first + count)
        self.update_descriptors(ids, features, rows)
        return ids

    def update_descriptors(self, ids: np.ndarray, features: Features, rows: np.ndarray) -> None:
        """Keep the latest appearance, which is closest to the next view."""
        is_orb = features.source[rows] == ORB
        self.orb[ids[is_orb]] = features.orb_descriptors[rows[is_orb]]
        self.moe[ids[~is_orb]] = features.moe_descriptors[rows[~is_orb] - features.num_orb]


class Tracker:
    """Sequential pose estimation from features."""

    def __init__(
        self,
        config: FrontendConfig,
        intrinsics: np.ndarray,
        image_size: tuple[int, int],
        estimate_depth: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        self.config, self.intrinsics, self.size = config, np.asarray(intrinsics, float), image_size
        self.estimate_depth = estimate_depth
        self.map = LandmarkMap()
        self.keyframes: list[Keyframe] = []
        self.velocity = np.eye(4)
        self.T_cw = np.eye(4)
        self.previous: Features | None = None
        self.previous_ids = np.empty(0, np.int64)
        self.frames_since_keyframe = 0
        self.keyframe_support = 0  # Pose inliers in the first frame after the keyframe

    def process(self, frame_id: int, image: np.ndarray, features: Features) -> TrackResult:
        """Track one frame. Frames must arrive in temporal order."""
        count = len(features)
        ids = np.full(count, -1, np.int64)
        matches, match_inliers = np.empty((0, 2), np.int64), np.empty(0, bool)
        predicted = self.velocity @ self.T_cw
        first = self.previous is None

        if not first:
            matches = match_frames(self.previous, features, self.config)
            match_inliers = epipolar_inliers(
                self.previous, features, matches, self.intrinsics, self.config.epipolar_threshold_px
            )
            good = matches[match_inliers]
            ids[good[:, 1]] = self.previous_ids[good[:, 0]]
            ids[(ids >= 0) & ~self.map.alive[np.maximum(ids, 0)]] = -1

        if first:
            status, pose = "initialized", np.eye(4)
        else:
            pose = self._solve(features, ids, predicted)
            status = "tracked"

            if pose is None:
                status, pose = "predicted", predicted
                ids[:] = -1

        errors, information, inliers, median_depth = self._support(features, ids, pose)
        ids[~inliers] = -1

        if status == "tracked":
            rows = np.flatnonzero(inliers)
            self.map.update_descriptors(ids[rows], features, rows)
            self.velocity = pose @ invert(self.T_cw)
        elif status == "predicted":
            # Without evidence, assume the camera slows down.
            self.velocity = np.eye(4)

        self.T_cw = pose
        result = TrackResult(
            pose=invert(pose),
            predicted_pose=invert(predicted),
            velocity=self.velocity.copy(),
            status=status,
            matches=matches,
            match_inliers=match_inliers,
            landmark_ids=ids,
            pose_inliers=inliers,
            reprojection_errors=errors,
            information=information,
            median_depth=median_depth,
        )

        self.frames_since_keyframe += 1

        if self._needs_keyframe(status, int(inliers.sum())):
            self._insert_keyframe(frame_id, image, features, result)

        self.previous, self.previous_ids = features, result.landmark_ids
        return result

    # -- Pose estimation ----------------------------------------------------

    def _solve(self, features: Features, ids: np.ndarray, predicted: np.ndarray) -> np.ndarray | None:
        """Estimate T_cw and complete the associations in ``ids``. None on failure."""
        config = self.config
        pose = self._pnp(features, ids, predicted)

        # Look for more landmarks around where they should appear. The motion
        # model alone is less certain than a PnP solution, so search wider.
        radius = config.projection_radius_px if pose is not None else 3 * config.projection_radius_px
        guess = pose if pose is not None else predicted
        self._associate(features, ids, guess, radius)
        refined = self._pnp(features, ids, guess)

        if refined is None:
            return None

        step = refined @ invert(self.T_cw)
        too_far = np.linalg.norm(step[:3, 3]) > MAX_STEP_M or rotation_angle_deg(step[:3, :3]) > MAX_STEP_DEG
        return None if too_far else refined

    def _pnp(self, features: Features, ids: np.ndarray, initial: np.ndarray) -> np.ndarray | None:
        """RANSAC PnP followed by robust refinement. Removes outliers from ``ids``."""
        from .. import amari_core

        config = self.config
        rows = np.flatnonzero(ids >= 0)

        if len(rows) < config.min_pose_inliers:
            return None

        points, pixels = self.map.positions[ids[rows]], features.pixels[rows].astype(np.float64)
        fx, fy, cx, cy = self.intrinsics
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        cv2.setRNGSeed(0)
        found, rotation, translation, support = cv2.solvePnPRansac(
            points, pixels, matrix, None, iterationsCount=200, reprojectionError=2 * config.pnp_threshold_px,
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
        )  # fmt: skip

        candidates = [initial]

        if found and support is not None and len(support) >= config.min_pose_inliers:
            solution = np.eye(4)
            solution[:3, :3], solution[:3, 3] = cv2.Rodrigues(rotation)[0], translation[:, 0]
            candidates.append(solution)

        # Refining from both starts and keeping the better one avoids depending
        # on either the motion model or the minimal solver being right.
        best, best_inliers = None, np.zeros(len(rows), bool)
        limit = config.pnp_threshold_px * np.sqrt(features.sigma[rows])

        for start in candidates:
            pose, errors, _ = amari_core.refine_pose(
                start, points, pixels, features.weights[rows].astype(float), self.intrinsics, config.huber_px
            )
            inliers = errors <= limit

            if inliers.sum() > best_inliers.sum():
                best, best_inliers = pose, inliers

        if best is None or best_inliers.sum() < config.min_pose_inliers:
            return None

        ids[rows[~best_inliers]] = -1
        return best

    def _associate(self, features: Features, ids: np.ndarray, T_cw: np.ndarray, radius: float) -> None:
        """Assign unmatched visible landmarks to unmatched features, in place."""
        taken = np.zeros(len(self.map), bool)
        taken[ids[ids >= 0]] = True
        candidates = np.flatnonzero(self.map.alive & ~taken)
        pixels, depth = project(T_cw, self.map.positions[candidates], self.intrinsics)
        width, height = self.size
        visible = (depth > MIN_DEPTH_M) & (pixels >= 0).all(axis=1) & (pixels < [width, height]).all(axis=1)
        candidates, pixels = candidates[visible], pixels[visible]

        pairs = match_projected(
            pixels, self.map.source[candidates], self.map.orb[candidates], self.map.moe[candidates],
            features, ids < 0, radius, self.config,
        )  # fmt: skip
        ids[pairs[:, 1]] = candidates[pairs[:, 0]]

    def _support(
        self, features: Features, ids: np.ndarray, T_cw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Evaluate the final pose: errors, information, inliers, median depth."""
        from .. import amari_core

        errors = np.full(len(ids), np.nan)
        inliers = np.zeros(len(ids), bool)
        rows = np.flatnonzero(ids >= 0)

        if not len(rows):
            return errors, np.zeros((6, 6)), inliers, 1.0

        points = self.map.positions[ids[rows]]
        _, residuals, information = amari_core.refine_pose(
            T_cw, points, features.pixels[rows].astype(float), features.weights[rows].astype(float),
            self.intrinsics, self.config.huber_px, 0,
        )  # fmt: skip
        errors[rows] = residuals
        inliers[rows] = residuals <= self.config.pnp_threshold_px * np.sqrt(features.sigma[rows])
        depth = project(T_cw, points, self.intrinsics)[1]
        return errors, information, inliers, float(np.median(depth))

    # -- Keyframes ----------------------------------------------------------

    def _needs_keyframe(self, status: str, support: int) -> bool:
        if status != "tracked":
            return True  # New landmarks at the assumed pose let tracking resume.

        # The frame after a keyframe sets the reference. Many landmarks of the
        # keyframe itself are new, and noise ones are never seen again; counting
        # them would demand a new keyframe at every frame in bad weather.
        if self.frames_since_keyframe == 1:
            self.keyframe_support = support
            return False

        return (
            self.frames_since_keyframe >= self.config.keyframe_max_gap
            or support < self.config.keyframe_min_tracked_ratio * self.keyframe_support
        )

    def _insert_keyframe(self, frame_id: int, image: np.ndarray, features: Features, result: TrackResult) -> None:
        depth = self.estimate_depth(image).astype(np.float64)
        ids = result.landmark_ids
        rows = np.flatnonzero(ids >= 0)
        columns, lines = np.rint(features.pixels).astype(int).T
        columns = np.clip(columns, 0, self.size[0] - 1)
        lines = np.clip(lines, 0, self.size[1] - 1)

        # The network's scale fluctuates between images. Fit it to the landmarks
        # already in view, so that all keyframes share the scale of the map.
        scale = 1.0

        if len(rows) >= self.config.min_pose_inliers:
            known = project(self.T_cw, self.map.positions[ids[rows]], self.intrinsics)[1]
            network = depth[lines[rows], columns[rows]]
            usable = (network > MIN_DEPTH_M) & (known > MIN_DEPTH_M)

            if usable.any():
                scale = float(np.median(known[usable] / network[usable]))

        depth *= scale
        feature_depth = depth[lines, columns]

        # New landmarks, most trustworthy features first.
        free = np.flatnonzero((ids < 0) & (feature_depth > MIN_DEPTH_M) & (feature_depth < MAX_DEPTH_M))
        free = free[_fair_order(features.weights[free], features.source[free])][: self.config.max_new_landmarks]
        positions = backproject(invert(self.T_cw), features.pixels[free], feature_depth[free], self.intrinsics)
        ids[free] = self.map.add(positions, features, free)

        used = np.flatnonzero(ids >= 0)
        self.keyframes.append(
            Keyframe(
                frame_id, self.T_cw.copy(), ids[used].copy(), features.pixels[used].astype(float),
                features.weights[used].astype(float), feature_depth[used],
            )  # fmt: skip
        )
        result.is_keyframe, result.depth = True, depth.astype(np.float32)
        self.frames_since_keyframe = 0

        if len(self.keyframes) >= 2:
            self._bundle_adjust(result)

    def _bundle_adjust(self, result: TrackResult) -> None:
        """Refine recent keyframes and their landmarks jointly."""
        from .. import amari_core

        window = self.keyframes[-self.config.ba_window :]
        older = self.keyframes[: -self.config.ba_window]
        local = np.unique(np.concatenate([keyframe.landmark_ids for keyframe in window]))

        # Older keyframes that see the same landmarks take part as fixed anchors.
        shared = [int(np.isin(keyframe.landmark_ids, local).sum()) for keyframe in older]
        strongest = sorted(range(len(older)), key=lambda index: (-shared[index], -index))[: self.config.ba_window]
        anchors = [older[index] for index in sorted(strongest) if shared[index] >= self.config.min_pose_inliers]
        cameras = anchors + window
        fixed = [True] * len(anchors) + [False] * len(window)

        if not anchors:
            fixed[0] = True

        camera_index = np.concatenate([np.full(len(k.landmark_ids), i) for i, k in enumerate(cameras)])
        observed = np.concatenate([keyframe.landmark_ids for keyframe in cameras])
        pixels = np.concatenate([keyframe.pixels for keyframe in cameras])
        weights = np.concatenate([keyframe.weights for keyframe in cameras])
        priors = np.concatenate([keyframe.prior_depth for keyframe in cameras])

        # A landmark seen once adds no constraint between cameras.
        counts = np.bincount(observed, minlength=len(self.map))
        keep = np.isin(observed, local) & (counts[observed] >= 2) & self.map.alive[observed]

        if keep.sum() < 2 * self.config.min_pose_inliers:
            return

        landmark_ids, point_index = np.unique(observed[keep], return_inverse=True)
        poses, points, _, _ = amari_core.bundle_adjust(
            [keyframe.T_cw for keyframe in cameras], fixed, self.map.positions[landmark_ids],
            camera_index[keep].astype(np.int32), point_index.astype(np.int32), pixels[keep], weights[keep],
            priors[keep], self.config.depth_prior_scale, self.intrinsics, self.config.huber_px,
            self.config.ba_iterations,
        )  # fmt: skip
        self.map.positions[landmark_ids] = points

        for keyframe, pose, is_fixed in zip(cameras, poses, fixed):
            if not is_fixed:
                keyframe.T_cw = pose
                result.revised_frames.append(keyframe.frame_id)
                result.revised_poses.append(invert(pose))

        self._cull(cameras, camera_index[keep], observed[keep], pixels[keep])

        # Continue from the revised pose. The online estimate stays as it was.
        self.T_cw = cameras[-1].T_cw.copy()

    def _cull(
        self, cameras: list[Keyframe], camera_index: np.ndarray, observed: np.ndarray, pixels: np.ndarray
    ) -> None:
        """Retire landmarks whose average reprojection error stays high."""
        errors = np.zeros(len(observed))

        for index, keyframe in enumerate(cameras):
            rows = camera_index == index
            projected, depth = project(keyframe.T_cw, self.map.positions[observed[rows]], self.intrinsics)
            distance = np.linalg.norm(projected - pixels[rows], axis=1)
            errors[rows] = np.where(depth > 0, distance, 1e3)

        total = np.bincount(observed, weights=errors, minlength=len(self.map))
        count = np.bincount(observed, minlength=len(self.map))
        self.map.alive &= ~(total > self.config.pnp_threshold_px * np.maximum(count, 1))


def _fair_order(weights: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Order features by weight within their source, and interleave the sources.

    Every prefix of the result holds both sources in proportion to their size.
    Sorting by weight alone would starve the source with the larger assumed noise.
    """
    position = np.empty(len(weights))

    for kind in np.unique(source):
        rows = np.flatnonzero(source == kind)
        rows = rows[np.argsort(-weights[rows], kind="stable")]
        position[rows] = (np.arange(len(rows)) + 0.5) / len(rows)

    return np.argsort(position, kind="stable")
