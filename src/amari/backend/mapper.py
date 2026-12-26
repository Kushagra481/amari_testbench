"""Stage 6: incremental 3D Gaussian mapping.

Follows the mapping half of the project notebook: Gaussians are created where
the current render is not opaque yet, then optimized against a window of
recent keyframes plus a few older ones.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from ..config import MappingConfig
from ..poses import invert
from .store import PARAMETERS, GaussianStore

LEARNING_RATES = {
    "means": 5e-4,
    "log_scales": 5e-3,
    "quats": 1e-3,
    "logit_opacity": 5e-2,
    "color_logit": 5e-3,
}

MIN_DEPTH_M, MAX_DEPTH_M = 0.1, 8.0
PROBES = 2  # Random probes per view for the information estimate.


@dataclass
class View:
    """A keyframe as the mapper sees it. Images stay in CPU memory until needed."""

    frame_id: int
    T_wc: np.ndarray
    image: torch.Tensor  # (H, W, 3) uint8
    depth: torch.Tensor  # (H, W) float16, network depth
    trust: torch.Tensor  # (H, W) uint8, 255 = fully trusted


class Mapper:
    """Builds and maintains the Gaussian map from a stream of keyframes."""

    def __init__(self, config: MappingConfig, intrinsics: np.ndarray, size: tuple[int, int], seed: int) -> None:
        self.config = config
        self.size = (size[0] // config.downscale, size[1] // config.downscale)
        # Pixel centres are at integer coordinates, hence the half-pixel shifts.
        scale = 1.0 / config.downscale
        focal, center = np.asarray(intrinsics[:2]) * scale, (np.asarray(intrinsics[2:]) + 0.5) * scale - 0.5
        self.intrinsics = torch.tensor([*focal, *center], dtype=torch.float32)
        fx, fy, cx, cy = self.intrinsics.tolist()
        # gsplat places pixel centres at half-integer coordinates.
        self._K = torch.tensor([[fx, 0, cx + 0.5], [0, fy, cy + 0.5], [0, 0, 1]], device="cuda")
        self.store = GaussianStore(config.region_size_m, config.storage == "hierarchical")
        self.views: list[View] = []
        self.retrieval_ms = float("nan")  # Of the latest update or render; NaN with flat storage.
        self._rng = np.random.default_rng(seed)
        self._generator = torch.Generator("cuda").manual_seed(seed)

    # -- Input --------------------------------------------------------------

    def shrink(self, image: np.ndarray) -> np.ndarray:
        """Resize an image to the mapping resolution."""
        return cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)

    def add_keyframe(
        self, frame_id: int, T_wc: np.ndarray, image: np.ndarray, depth: np.ndarray, trust: np.ndarray | None,
        densify: bool,
    ) -> dict[str, int]:  # fmt: skip
        """Integrate one keyframe. Returns the numbers of added and removed Gaussians.

        Args:
            densify: Whether new Gaussians may be created. Switched off for
                keyframes with an unreliable pose, whose geometry would be wrong.
        """
        if trust is None or not self.config.use_trust:
            weights = np.full(self.size[::-1], 255, np.uint8)
        else:
            resized = cv2.resize(trust.astype(np.float32), self.size, interpolation=cv2.INTER_LINEAR)
            weights = (resized * 255).astype(np.uint8)

        view = View(
            frame_id,
            T_wc.copy(),
            torch.from_numpy(self.shrink(image)),
            torch.from_numpy(cv2.resize(depth, self.size, interpolation=cv2.INTER_NEAREST)).half(),
            torch.from_numpy(weights),
        )
        self.views.append(view)
        window = self.views[-self.config.window :]
        older = self.views[: -self.config.window]
        replay = min(self.config.replay, len(older))
        chosen = window + [older[i] for i in self._rng.choice(len(older), replay, replace=False)] if replay else window

        self._retrieve([self._w2c(item) for item in chosen])
        added, removed = self._densify(view) if densify else (0, 0)

        if self.store.num_active:
            self._optimize(chosen)
            self._measure_contribution(window)
            removed += self._clean()

        self.store.refresh_regions()
        return {"added": added, "removed": removed}

    def revise(self, poses: dict[int, np.ndarray]) -> None:
        """Apply revised keyframe poses and move the attached Gaussians along."""
        motions = {}

        for view in self.views:
            if view.frame_id in poses:
                motions[view.frame_id] = poses[view.frame_id] @ invert(view.T_wc)
                view.T_wc = poses[view.frame_id].copy()

        self.store.move_anchors(motions)

    # -- Rendering ----------------------------------------------------------

    def render_from(self, T_wc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render colour (uint8), depth and opacity from a camera-to-world pose."""
        w2c = torch.as_tensor(invert(T_wc), dtype=torch.float32, device="cuda")
        self._retrieve([w2c])

        if not self.store.num_active:
            width, height = self.size
            return np.zeros((height, width, 3), np.uint8), np.zeros((height, width)), np.zeros((height, width))

        with torch.no_grad():
            color, depth, alpha = self._render(self.store.active, w2c)

        image = (color.clamp(0, 1) * 255).round().byte().cpu().numpy()
        return image, depth.cpu().numpy(), alpha.cpu().numpy()

    def _render(self, p: dict[str, torch.Tensor], w2c: torch.Tensor):
        output, alpha, _ = rasterization(
            p["means"], F.normalize(p["quats"], dim=-1), p["log_scales"].exp(), torch.sigmoid(p["logit_opacity"]),
            torch.sigmoid(p["color_logit"]), w2c[None], self._K[None], self.size[0], self.size[1],
            render_mode="RGB+ED",
        )  # fmt: skip
        return output[0, ..., :3], output[0, ..., 3], alpha[0, ..., 0]

    def _w2c(self, view: View) -> torch.Tensor:
        return torch.as_tensor(invert(view.T_wc), dtype=torch.float32, device="cuda")

    def _retrieve(self, views: list[torch.Tensor]) -> None:
        """Load the regions that the views need, and measure how long that takes."""
        if not self.store.hierarchical:
            return

        torch.cuda.synchronize()
        begin = time.perf_counter()
        self.store.set_working_set(views, self.intrinsics, self.size)
        torch.cuda.synchronize()
        self.retrieval_ms = 1e3 * (time.perf_counter() - begin)

    # -- Map updates --------------------------------------------------------

    def _densify(self, view: View) -> tuple[int, int]:
        """Create Gaussians where the map does not cover the view yet."""
        depth = view.depth.cuda().float()
        missing = (depth > MIN_DEPTH_M) & (depth < MAX_DEPTH_M)

        if self.store.num_active:
            with torch.no_grad():
                missing &= self._render(self.store.active, self._w2c(view))[2] < self.config.alpha_threshold

        rows, columns = torch.nonzero(missing, as_tuple=True)
        available = len(rows)

        if not available:
            return 0, 0

        # In proportion to the uncovered area. A fixed number would pile Gaussians
        # onto small gaps and push useful ones out of the budget.
        limit = min(self.config.new_gaussians, int(np.ceil(available / self.config.pixels_per_gaussian)))
        limit = min(limit, self.config.max_gaussians or limit)
        pick = torch.randperm(available, device="cuda", generator=self._generator)[:limit]
        rows, columns = rows[pick], columns[pick]
        fx, fy, cx, cy = self.intrinsics.tolist()
        z = depth[rows, columns]
        camera = torch.stack([(columns - cx) * z / fx, (rows - cy) * z / fy, z], 1)
        T_wc = torch.as_tensor(view.T_wc, dtype=torch.float32, device="cuda")
        colors = view.image.cuda()[rows, columns].float() / 255

        # Each sample stands for several pixels; size it so that they get covered.
        size = z / fx * 0.6 * (available / len(rows)) ** 0.5
        removed = self.store.make_room(len(rows), self.config.max_gaussians, self.config.policy)
        self.store.add(
            {
                "means": camera @ T_wc[:3, :3].T + T_wc[:3, 3],
                "log_scales": size.log()[:, None].repeat(1, 3),
                "quats": torch.tensor([1.0, 0, 0, 0], device="cuda").repeat(len(rows), 1),
                "logit_opacity": torch.zeros(len(rows), device="cuda"),
                "color_logit": torch.logit(colors.clamp(0.02, 0.98)),
            },
            view.frame_id,
        )
        return len(rows), removed

    def _optimize(self, views: list[View]) -> None:
        """Fit the active Gaussians to the given views."""
        parameters = {key: self.store.active[key].detach().requires_grad_(True) for key in PARAMETERS}
        optimizer = torch.optim.Adam([{"params": [parameters[k]], "lr": lr} for k, lr in LEARNING_RATES.items()])
        prepared = [
            (
                self._w2c(view),
                view.image.cuda().float() / 255,
                view.depth.cuda().float(),
                0.25 + 0.75 * view.trust.cuda().float() / 255,
            )
            for view in views
        ]
        order: list[int] = []

        for _ in range(self.config.iterations):
            # Go through all views in random order before repeating any.
            if not order:
                order = self._rng.permutation(len(prepared)).tolist()

            w2c, target, depth_prior, weight = prepared[order.pop()]
            color, depth, alpha = self._render(parameters, w2c)
            loss = self._loss(color, depth, alpha, target, depth_prior, weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        self.store.active.update({key: value.detach() for key, value in parameters.items()})

    def _loss(self, color, depth, alpha, target, depth_prior, weight) -> torch.Tensor:
        l1 = (weight[..., None] * (color - target).abs()).mean()
        structure = (weight * (1 - ssim_map(color, target))).mean()
        valid = (depth_prior > MIN_DEPTH_M) & (depth_prior < MAX_DEPTH_M) & (alpha.detach() > 0.5)
        geometry = (depth[valid].clamp(min=1e-3).log() - depth_prior[valid].log()).abs().mean() if valid.any() else 0.0
        mix = self.config.ssim_weight
        return (1 - mix) * l1 + mix * structure + self.config.depth_weight * geometry

    def _measure_contribution(self, views: list[View]) -> None:
        """Update each Gaussian's Fisher information about its position.

        For unit image noise this is the trace of J^T J, where J holds the
        derivatives of all rendered pixels with respect to the Gaussian centre.
        Moving a Gaussian is the opposite of moving the camera, so the same
        number says how much the Gaussian helps to localize a camera.

        J is far too large to form. For a random sign image v, the squared
        gradient of <v, render> has exactly this trace as expected value, and
        costs one backward pass.
        """
        active = self.store.active
        means = active["means"].detach().requires_grad_(True)
        frozen = {**{key: active[key].detach() for key in PARAMETERS}, "means": means}

        for view in views:
            information = torch.zeros(len(means), device="cuda")

            for _ in range(PROBES):
                color = self._render(frozen, self._w2c(view))[0]
                signs = torch.randint(0, 2, color.shape, device="cuda", generator=self._generator) * 2.0 - 1.0
                (gradient,) = torch.autograd.grad((signs * color).sum(), means)
                information += gradient.square().sum(1) / PROBES

            # Running mean over the views that saw the Gaussian, with the most
            # recent ones dominating once there are more than ten.
            seen = information > 0
            active["observations"] += seen.int()
            rate = 1.0 / active["observations"].clamp(1, 10)
            updated = active["contribution"] + rate * (information - active["contribution"])
            active["contribution"] = torch.where(seen, updated, active["contribution"])
            active["last_seen"] = torch.where(
                seen, active["last_seen"].clamp(min=view.frame_id), active["last_seen"]
            )

    def _clean(self) -> int:
        """Remove broken Gaussians and, unless pruning is off, invisible ones."""
        active = self.store.active
        keep = torch.ones(self.store.num_active, dtype=torch.bool, device="cuda")

        for key in PARAMETERS:
            keep &= torch.isfinite(active[key].reshape(len(keep), -1)).all(1)

        if self.config.policy != "no_pruning":
            keep &= torch.sigmoid(active["logit_opacity"]) > self.config.min_opacity

        self.store.keep_active(keep)
        return int((~keep).sum())


def ssim_map(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Structural similarity per pixel of two (H, W, 3) images in [0, 1]."""
    offsets = torch.arange(11, device=a.device, dtype=torch.float32) - 5
    line = torch.exp(-(offsets**2) / (2 * 1.5**2))
    line = line / line.sum()

    def blur(x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        x = F.conv2d(x, line.view(1, 1, 1, -1).repeat(channels, 1, 1, 1), padding=(0, 5), groups=channels)
        return F.conv2d(x, line.view(1, 1, -1, 1).repeat(channels, 1, 1, 1), padding=(5, 0), groups=channels)

    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    # One filter pass for all five statistics is faster than five passes.
    mean_a, mean_b, aa, bb, ab = blur(torch.cat([a, b, a * a, b * b, a * b], 1)).chunk(5, 1)
    variance_a, variance_b, covariance = aa - mean_a**2, bb - mean_b**2, ab - mean_a * mean_b
    c1, c2 = 0.01**2, 0.03**2
    numerator = (2 * mean_a * mean_b + c1) * (2 * covariance + c2)
    return (numerator / ((mean_a**2 + mean_b**2 + c1) * (variance_a + variance_b + c2)))[0].mean(0)
