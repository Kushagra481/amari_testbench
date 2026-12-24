"""Stage 7: hierarchical storage of the Gaussian map.

Gaussian layer: one row per Gaussian with its attributes and bookkeeping.
Spatial layer:  cubic regions, each holding the Gaussians whose centre lies in it.

The two are linked by the ``region`` column. Only regions needed by the current
views are kept on the GPU ("active"); all others wait in CPU memory
("archived"). With ``flat`` storage everything stays active.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Attributes that are optimized, and attributes that are only tracked.
PARAMETERS = ("means", "log_scales", "quats", "logit_opacity", "color_logit")
BOOKKEEPING = ("anchor", "observations", "last_seen", "contribution", "region")

# Region coordinates are packed into one integer with 20 bits per axis.
_OFFSET, _BITS = 1 << 19, 20


@dataclass
class RegionSummary:
    """One entry of the spatial layer."""

    centers: np.ndarray  # (R, 3)
    active: np.ndarray  # (R,) number of Gaussians on the GPU
    archived: np.ndarray  # (R,) number of Gaussians in CPU memory


def pack_regions(points: torch.Tensor, size: float) -> torch.Tensor:
    """Return the region id of each point."""
    cells = torch.floor(points / size).long() + _OFFSET
    return (cells[:, 0] << (2 * _BITS)) | (cells[:, 1] << _BITS) | cells[:, 2]


def region_centers(ids: torch.Tensor, size: float) -> torch.Tensor:
    """Return the centre of each region id."""
    mask = (1 << _BITS) - 1
    cells = torch.stack([ids >> (2 * _BITS), (ids >> _BITS) & mask, ids & mask], 1) - _OFFSET
    return (cells.float() + 0.5) * size


class GaussianStore:
    """Gaussians with a spatial index, split between GPU and CPU memory."""

    def __init__(self, region_size: float, hierarchical: bool, device: str = "cuda") -> None:
        self.region_size, self.hierarchical, self.device = region_size, hierarchical, device
        self.active = _empty(device)
        self.archive: dict[int, dict[str, torch.Tensor]] = {}

    # -- Size ---------------------------------------------------------------

    @property
    def num_active(self) -> int:
        return len(self.active["means"])

    @property
    def num_archived(self) -> int:
        return sum(len(block["means"]) for block in self.archive.values())

    def __len__(self) -> int:
        return self.num_active + self.num_archived

    def megabytes(self) -> tuple[float, float]:
        """Memory of the active and the archived part."""
        archived = sum(_bytes(block) for block in self.archive.values())
        return _bytes(self.active) / 2**20, archived / 2**20

    # -- Gaussian layer -----------------------------------------------------

    def add(self, parameters: dict[str, torch.Tensor], anchor: int) -> None:
        """Append new Gaussians, created from the keyframe with frame id ``anchor``."""
        count = len(parameters["means"])
        new = {key: parameters[key].detach().to(self.device) for key in PARAMETERS}
        new["anchor"] = torch.full((count,), anchor, dtype=torch.int32, device=self.device)
        new["observations"] = torch.zeros(count, dtype=torch.int32, device=self.device)
        new["last_seen"] = new["anchor"].clone()
        new["contribution"] = torch.zeros(count, device=self.device)
        new["region"] = pack_regions(new["means"], self.region_size)
        self.active = {key: torch.cat([self.active[key], new[key]]) for key in self.active}

    def keep_active(self, mask: torch.Tensor) -> None:
        """Delete active Gaussians where ``mask`` is False."""
        self.active = {key: value[mask] for key, value in self.active.items()}

    def refresh_regions(self) -> None:
        """Reassign regions after optimization has moved the centres."""
        self.active["region"] = pack_regions(self.active["means"], self.region_size)

    def move_anchors(self, motions: dict[int, np.ndarray]) -> None:
        """Move Gaussians rigidly along with the keyframe that created them.

        Args:
            motions: World-frame transform for each revised keyframe.
        """
        if not motions:
            return

        # Moved Gaussians can leave their region, so archived ones return to the
        # active set, where regions are recomputed.
        anchors = torch.tensor(list(motions), dtype=torch.int32)
        affected = [key for key, block in self.archive.items() if torch.isin(block["anchor"], anchors).any()]
        self._activate(affected)

        for anchor, motion in motions.items():
            rows = self.active["anchor"] == anchor

            if not rows.any():
                continue

            transform = torch.as_tensor(motion, dtype=torch.float32, device=self.device)
            means = self.active["means"][rows]
            self.active["means"][rows] = means @ transform[:3, :3].T + transform[:3, 3]
            rotation = _matrix_to_quaternion(transform[:3, :3])
            self.active["quats"][rows] = _multiply(rotation, self.active["quats"][rows])

        self.refresh_regions()

    # -- Spatial layer ------------------------------------------------------

    def region_ids(self) -> torch.Tensor:
        """Sorted ids of all regions that hold at least one Gaussian (on the CPU)."""
        archived = torch.tensor(list(self.archive), dtype=torch.long)
        return torch.unique(torch.cat([self.active["region"].cpu(), archived]))

    def neighbourhood(self, point: np.ndarray, radius: float) -> torch.Tensor:
        """Ids of non-empty regions that may contain Gaussians within ``radius``."""
        ids = self.region_ids()
        offset = region_centers(ids, self.region_size) - torch.as_tensor(point, dtype=torch.float32)
        # Distance from the point to the nearest face of each cube.
        gap = (offset.abs() - self.region_size / 2).clamp(min=0)
        return ids[gap.norm(dim=1) <= radius]

    def summary(self) -> RegionSummary:
        """Describe all regions, for logging."""
        ids = self.region_ids()
        members, counts = torch.unique(self.active["region"].cpu(), return_counts=True)
        active = torch.zeros(len(ids), dtype=torch.long)
        active[torch.searchsorted(ids, members)] = counts
        archived = [len(self.archive[key]["means"]) if key in self.archive else 0 for key in ids.tolist()]
        return RegionSummary(
            region_centers(ids, self.region_size).numpy(), active.numpy(), np.array(archived, np.int64)
        )

    def set_working_set(self, views: list[torch.Tensor], intrinsics: torch.Tensor, size: tuple[int, int]) -> None:
        """Keep exactly the regions visible from ``views`` (T_cw matrices) active."""
        if not self.hierarchical or not views:
            return

        ids = self.region_ids()
        centers = region_centers(ids, self.region_size)
        needed = torch.zeros(len(ids), dtype=torch.bool)

        for view in views:
            needed |= _sphere_in_view(centers, 0.87 * self.region_size, view.cpu(), intrinsics.cpu(), size)

        wanted = set(ids[needed].tolist())
        self._activate([key for key in self.archive if key in wanted])
        self._deactivate(torch.tensor(sorted(wanted), dtype=torch.long, device=self.device))

    def activate_all(self) -> None:
        """Bring the complete map to the GPU."""
        self._activate(list(self.archive))

    def _activate(self, keys: list[int]) -> None:
        if keys:
            blocks = [self.archive.pop(key) for key in keys]
            self.active = {
                key: torch.cat([self.active[key], *(block[key].to(self.device) for block in blocks)])
                for key in self.active
            }

    def _deactivate(self, wanted: torch.Tensor) -> None:
        leaving = ~torch.isin(self.active["region"], wanted)

        if not leaving.any():
            return

        # One transfer for all, then split by region on the CPU.
        moved = {key: value[leaving].cpu() for key, value in self.active.items()}
        self.keep_active(~leaving)
        order = torch.argsort(moved["region"], stable=True)
        keys, counts = torch.unique_consecutive(moved["region"][order], return_counts=True)

        for key, rows in zip(keys.tolist(), torch.split(order, counts.tolist())):
            block = {name: value[rows] for name, value in moved.items()}
            old = self.archive.get(key)
            self.archive[key] = (
                block if old is None else {name: torch.cat([old[name], block[name]]) for name in block}
            )

    # -- Memory policies ----------------------------------------------------

    def make_room(self, incoming: int, budget: int | None, policy: str) -> int:
        """Delete Gaussians so that ``incoming`` new ones fit the budget.

        The budget covers active and archived Gaussians together, and the lowest
        scores go first wherever they are stored. Returns the number deleted.
        """
        if policy == "no_pruning" or budget is None:
            return 0

        excess = len(self) + incoming - budget

        if excess <= 0:
            return 0

        keys = list(self.archive)
        blocks = [self.active, *(self.archive[key] for key in keys)]
        scores = torch.cat([_score(block, policy).cpu() for block in blocks])
        doomed = torch.zeros(len(scores), dtype=torch.bool)
        # A stable sort makes ties go to the older row, independent of the device.
        doomed[torch.argsort(scores, stable=True)[:excess]] = True
        parts = torch.split(doomed, [len(block["means"]) for block in blocks])
        self.keep_active(~parts[0].to(self.device))

        for key, part in zip(keys, parts[1:]):
            if part.all():
                del self.archive[key]
            elif part.any():
                self.archive[key] = {name: value[~part] for name, value in self.archive[key].items()}

        return int(doomed.sum())

    def snapshot(self) -> dict[str, np.ndarray]:
        """Copy all Gaussians to NumPy arrays without changing where they are stored."""
        blocks = [self.active, *self.archive.values()]
        return {key: torch.cat([block[key].detach().cpu() for block in blocks]).numpy() for key in self.active}


def _score(block: dict[str, torch.Tensor], policy: str) -> torch.Tensor:
    """Value of keeping each Gaussian. The lowest is deleted first."""
    if policy == "fifo":
        return block["anchor"].double()  # The creating keyframe is also the age.
    if policy == "opacity":
        return block["logit_opacity"].double()
    if policy == "information_aware":
        return block["contribution"].double()

    raise ValueError(f"unknown policy {policy!r}")


def _empty(device: str) -> dict[str, torch.Tensor]:
    shapes = {"means": (0, 3), "log_scales": (0, 3), "quats": (0, 4), "color_logit": (0, 3)}
    types = {"anchor": torch.int32, "observations": torch.int32, "last_seen": torch.int32,
             "region": torch.int64}  # fmt: skip
    return {
        key: torch.empty(shapes.get(key, (0,)), dtype=types.get(key, torch.float32), device=device)
        for key in PARAMETERS + BOOKKEEPING
    }


def _bytes(block: dict[str, torch.Tensor]) -> int:
    return sum(value.numel() * value.element_size() for value in block.values())


def _sphere_in_view(
    centers: torch.Tensor, radius: float, T_cw: torch.Tensor, intrinsics: torch.Tensor, size: tuple[int, int]
) -> torch.Tensor:
    """Conservative test whether spheres touch the camera frustum."""
    camera = centers @ T_cw[:3, :3].T + T_cw[:3, 3]
    fx, fy, cx, cy = intrinsics.tolist()
    width, height = size
    inside = camera[:, 2] > -radius

    # Signed distance to each side plane through the camera centre.
    for normal in ([fx, 0, cx], [-fx, 0, width - cx], [0, fy, cy], [0, -fy, height - cy]):
        plane = torch.tensor(normal, dtype=torch.float32)
        inside &= camera @ (plane / plane.norm()) > -radius

    return inside


def _matrix_to_quaternion(rotation: torch.Tensor) -> torch.Tensor:
    """Convert one rotation matrix to a quaternion (w, x, y, z), as gsplat expects."""
    from amari_testbench.geometry import matrices_to_quaternions

    x, y, z, w = matrices_to_quaternions(rotation.double().cpu().numpy()[None])[0]
    return torch.tensor([w, x, y, z], dtype=torch.float32, device=rotation.device)


def _multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Hamilton product of one quaternion with many, order (w, x, y, z)."""
    w, x, y, z = left
    matrix = torch.stack(
        [
            torch.stack([w, -x, -y, -z]),
            torch.stack([x, w, -z, y]),
            torch.stack([y, z, w, -x]),
            torch.stack([z, -y, x, w]),
        ]
    )
    return right @ matrix.T
