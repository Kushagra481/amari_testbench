"""Stages 8 and 9: occupancy map and path planning.

The occupancy map is independent of the Gaussian map. It stores log-odds per
voxel, fused from the depth of each keyframe. Voxels are free, occupied, or
unknown because no ray has reached them.

The hand-held camera moves in three dimensions, so planning is done in 3D for a
spherical robot. The camera follows its recorded path, not the plan.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..config import NavigationConfig
from ..poses import backproject, pixel_grid

HIT, MISS = 0.85, -0.4  # Log-odds updates of a standard inverse sensor model.
MIN_LOG_ODDS, MAX_LOG_ODDS = -2.0, 3.5
OCCUPIED, FREE = 0.7, -0.3
MARGIN_M = 0.6  # Extra space around the mapped area, so that paths can go around it.


class OccupancyMap:
    """Dense log-odds grid that grows with the mapped area."""

    def __init__(self, voxel_size: float) -> None:
        self.voxel = voxel_size
        self.origin = np.zeros(3, np.int64)  # Global index of cell (0, 0, 0).
        self.log_odds = np.zeros((1, 1, 1), np.float32)
        self.observed = np.zeros((1, 1, 1), bool)

    @property
    def occupied(self) -> np.ndarray:
        return self.log_odds > OCCUPIED

    @property
    def free(self) -> np.ndarray:
        return self.observed & (self.log_odds < FREE)

    def cell(self, points: np.ndarray) -> np.ndarray:
        """Grid indices of world points. They may lie outside the grid."""
        return np.floor(np.asarray(points) / self.voxel).astype(np.int64) - self.origin

    def center(self, cells: np.ndarray) -> np.ndarray:
        """World coordinates of cell centres."""
        return (np.asarray(cells) + self.origin + 0.5) * self.voxel

    def contains(self, cells: np.ndarray) -> np.ndarray:
        """Whether each cell index lies inside the grid."""
        return ((cells >= 0) & (cells < self.log_odds.shape)).all(axis=-1)

    def ensure(self, points: np.ndarray) -> None:
        """Grow the grid so that it covers the points plus a margin."""
        margin = int(np.ceil(MARGIN_M / self.voxel))
        cells = self.cell(points)
        low, high = cells.min(axis=0) - margin, cells.max(axis=0) + margin + 1
        before = np.maximum(-low, 0)
        after = np.maximum(high - self.log_odds.shape, 0)

        if before.any() or after.any():
            padding = list(zip(before, after))
            self.log_odds = np.pad(self.log_odds, padding)
            self.observed = np.pad(self.observed, padding)
            self.origin = self.origin - before

    def integrate(
        self, T_wc: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, stride: int, max_range: float
    ) -> None:
        """Fuse one depth image: free along each ray, occupied at its end."""
        pixels = pixel_grid(*depth.shape, stride)
        z = depth[pixels[:, 1], pixels[:, 0]].astype(np.float64)

        # Interpolated depth at object borders lies in empty space. Skip pixels
        # where depth changes by more than 10 % within one stride.
        gradient = np.hypot(*np.gradient(depth.astype(np.float32)))[pixels[:, 1], pixels[:, 0]]
        valid = (z > 0.1) & (gradient * stride < 0.1 * z)
        pixels, z = pixels[valid], z[valid]

        if not len(z):
            return

        # Beyond the range limit a ray still proves that the space before it is free.
        ends_in_range = z <= max_range
        ends = backproject(T_wc, pixels, np.minimum(z, max_range), intrinsics)
        start = T_wc[:3, 3]
        self.ensure(np.vstack([ends, start]))

        lengths = np.linalg.norm(ends - start, axis=1)
        steps = np.arange(0.0, lengths.max(), 0.5 * self.voxel)
        directions = (ends - start) / lengths[:, None]
        # Stop one voxel early, since the surface itself is not free.
        ray, step = np.nonzero(steps[None] < lengths[:, None] - self.voxel)
        samples = start + directions[ray] * steps[step, None]

        free = np.unique(self._flat(self.cell(samples)))
        hit = np.unique(self._flat(self.cell(ends[ends_in_range])))
        free = np.setdiff1d(free, hit, assume_unique=True)

        # Every voxel is updated once per image, however many rays touch it.
        log_odds = self.log_odds.reshape(-1)
        log_odds[free] = np.maximum(log_odds[free] + MISS, MIN_LOG_ODDS)
        log_odds[hit] = np.minimum(log_odds[hit] + HIT, MAX_LOG_ODDS)
        observed = self.observed.reshape(-1)
        observed[free] = observed[hit] = True

    def _flat(self, cells: np.ndarray) -> np.ndarray:
        return np.ravel_multi_index(cells.T, self.log_odds.shape)


@dataclass
class Plan:
    """Outcome of one planning request."""

    frame_id: int
    reason: str  # "initial", "blocked", "off_path" or "retry"
    status: str  # "ok" or "no_path"
    path: np.ndarray  # (N, 3) in the map frame, empty without a path
    planning_ms: float
    expanded: int
    length_m: float = float("nan")
    clearance_m: float = float("nan")  # Smallest distance to an occupied voxel.
    unknown_fraction: float = float("nan")  # Share of the path in unseen space.


@dataclass
class Navigator:
    """Owns the map, the goal and the current plan."""

    config: NavigationConfig
    goal: np.ndarray
    plan: Plan | None = None
    history: list[Plan] = field(default_factory=list)
    frozen: bool = False

    def __post_init__(self) -> None:
        self.map = OccupancyMap(self.config.voxel_size_m)

    def update_map(self, T_wc: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray) -> None:
        """Fuse a keyframe, unless the map is frozen (static baseline)."""
        if not self.frozen:
            self.map.integrate(T_wc, depth, intrinsics, self.config.ray_stride, self.config.max_range_m)

    def step(self, frame_id: int, position: np.ndarray, map_changed: bool) -> Plan | None:
        """Check the current plan and replan if needed. Returns a new plan or None."""
        reason = None

        if self.plan is None:
            reason = "initial"
        elif self.plan.status != "ok":
            reason = "retry" if map_changed else None
        elif map_changed and not self._is_clear(self._remaining(position)):
            reason = "blocked"
        elif np.linalg.norm(self.plan.path - position, axis=1).min() > self.config.replan_distance_m:
            reason = "off_path"

        if reason is None:
            return None

        self.plan = self._search(frame_id, reason, position)
        self.history.append(self.plan)
        return self.plan

    def _remaining(self, position: np.ndarray) -> np.ndarray:
        """The part of the path that still lies ahead."""
        return self.plan.path[int(np.linalg.norm(self.plan.path - position, axis=1).argmin()) :]

    def _is_clear(self, path: np.ndarray) -> bool:
        cells = self.map.cell(path)
        cells = cells[self.map.contains(cells)]
        clearance = distance_transform_edt(~self.map.occupied) * self.map.voxel
        # The first cells surround the robot. It is there, so they are passable.
        return bool((clearance[tuple(cells[2:].T)] >= self.config.robot_radius_m).all())

    def _search(self, frame_id: int, reason: str, position: np.ndarray) -> Plan:
        from .. import amari_core

        started = time.perf_counter()
        self.map.ensure(np.vstack([position, self.goal]))
        occupied = self.map.occupied
        # Without any obstacle the transform has no reference; use a large distance.
        clearance = (
            distance_transform_edt(~occupied) * self.map.voxel if occupied.any() else np.full(occupied.shape, 1e3)
        )
        radius = self.config.robot_radius_m
        passable = clearance >= radius
        cost = np.where(self.map.free, 1.0, self.config.unknown_cost)
        cost += np.clip(2.0 - clearance / radius, 0.0, 1.0)  # Prefer some distance.
        cost = np.where(passable, cost, 0.0).astype(np.float32)

        start, goal = self._nearest(passable, position), self._nearest(passable, self.goal)
        cells, expanded = amari_core.astar(cost, start, goal) if start and goal else ([], 0)
        elapsed = 1e3 * (time.perf_counter() - started)

        if not cells:
            return Plan(frame_id, reason, "no_path", np.empty((0, 3)), elapsed, expanded)

        rows = np.array(cells)
        path = self.map.center(rows)
        inside = tuple(rows.T)
        return Plan(
            frame_id, reason, "ok", path, elapsed, expanded,
            float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            float(clearance[inside].min()) if occupied.any() else float("inf"),
            float((~self.map.observed[inside]).mean()),
        )  # fmt: skip

    def _nearest(self, passable: np.ndarray, point: np.ndarray, reach_m: float = 0.5) -> tuple[int, ...] | None:
        """Closest passable cell to a point, or None if there is none within reach.

        Coarse voxels can put the robot's own cell too close to an obstacle.
        """
        cell = self.map.cell(point)
        reach = int(np.ceil(reach_m / self.map.voxel))
        low, high = np.maximum(cell - reach, 0), np.minimum(cell + reach + 1, passable.shape)
        block = passable[tuple(slice(a, b) for a, b in zip(low, high))]
        candidates = np.argwhere(block) + low

        if not len(candidates):
            return None

        distances = np.linalg.norm(candidates - cell, axis=1)
        best = int(distances.argmin())
        return tuple(int(v) for v in candidates[best]) if distances[best] <= reach else None
