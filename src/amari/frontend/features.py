"""Stage 2: ORB and MoE features, fused with their provenance.

Both extractors see the same image independently. Their features are then
concatenated, ORB first, and ``source`` records which extractor each came from.
Descriptors of the two kinds are never compared with each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from amari_testbench.errors import InputError

ORB, MOE = 0, 1
SOURCE_NAMES = ("orb", "moe")

ORB_SCALE = 1.2  # Size ratio between pyramid levels.
MOE_SIGMA_PX = 1.5  # Assumed localization noise of MoE keypoints.
MOE_DIM = 128


@dataclass
class MoeOutput:
    """Frame-level outputs of the network. Diagnostics, except for ``trust``."""

    router: np.ndarray  # (5,) routing probabilities: fog, night, rain, snow, clear.
    trust: np.ndarray  # (H/8, W/8) in [0, 1]; low on glare, drops, moving things.


@dataclass
class Features:
    """Fused features of one frame. Row i of every per-feature array belongs together."""

    pixels: np.ndarray  # (N, 2) float32
    source: np.ndarray  # (N,) uint8, ORB or MOE
    sigma: np.ndarray  # (N,) float32, localization noise in pixels
    trust: np.ndarray  # (N,) float32 in [0, 1]
    orb_descriptors: np.ndarray  # (N_orb, 32) uint8, for the first N_orb features
    moe_descriptors: np.ndarray  # (N_moe, 128) float16, unit length, for the rest
    moe: MoeOutput | None = None

    def __len__(self) -> int:
        return len(self.pixels)

    @property
    def num_orb(self) -> int:
        return len(self.orb_descriptors)

    @property
    def weights(self) -> np.ndarray:
        """Measurement weights: inverse variance, reduced where the MoE sees trouble.

        The floor keeps a wrong trust map from switching measurements off.
        """
        return (0.25 + 0.75 * self.trust) / self.sigma**2


class OrbExtractor:
    """ORB with a per-cell quota, so that texture-rich areas cannot take all features."""

    def __init__(self, count: int, cell_px: int = 40) -> None:
        self.count, self.cell = count, cell_px
        # Detect more than needed, because the quota discards clustered ones.
        self._orb = cv2.ORB_create(nfeatures=3 * count, scaleFactor=ORB_SCALE, nlevels=8, fastThreshold=7)

    def __call__(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return pixels, noise per feature, and descriptors."""
        keypoints = self._orb.detect(gray, None)

        if not keypoints:
            return np.empty((0, 2), np.float32), np.empty(0, np.float32), np.empty((0, 32), np.uint8)

        height, width = gray.shape
        columns = width // self.cell + 1
        quota = max(1, 2 * self.count // (columns * (height // self.cell + 1)))
        used: dict[int, int] = {}
        kept = []

        for point in sorted(keypoints, key=lambda item: -item.response):
            cell = int(point.pt[1] // self.cell) * columns + int(point.pt[0] // self.cell)

            if used.get(cell, 0) < quota:
                used[cell] = used.get(cell, 0) + 1
                kept.append(point)

            if len(kept) == self.count:
                break

        kept, descriptors = self._orb.compute(gray, kept)
        pixels = np.array([point.pt for point in kept], np.float32).reshape(-1, 2)
        sigma = np.array([ORB_SCALE**point.octave for point in kept], np.float32)
        return pixels, sigma, descriptors


class MoeExtractor:
    """Keypoints and descriptors from the weather MoE.

    The network output has one descriptor per 8x8 pixels, which is too coarse to
    localize a point. Positions therefore come from image corners, ranked by
    corner strength times the trust the expert assigns to that place.
    Descriptors are interpolated from the network at those positions.
    """

    def __init__(self, checkpoint: Path, count: int) -> None:
        import torch

        from ..moe.model import WeatherMoE

        if not checkpoint.is_file():
            raise InputError(f"{checkpoint}: MoE checkpoint not found; train it with python -m amari.moe.train")

        self.count = count
        self.model = WeatherMoE(pretrained=False)
        # weights_only: a checkpoint must not be able to run code when loaded.
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        self.model.cuda().eval()

    def __call__(self, image: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, MoeOutput]:
        """Return pixels, descriptors, and frame-level outputs."""
        import torch

        from ..moe.losses import sample_map
        from ..moe.train import to_tensor

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            maps = self.model(to_tensor(image.astype(np.float32) / 255)[None].cuda())

        trust = (maps["geometry"] * maps["temporal"])[0, 0].float().cpu().numpy()
        router = maps["router_logits"][0].float().softmax(0).cpu().numpy()

        height, width = gray.shape
        full_trust = cv2.resize(trust, (width, height), interpolation=cv2.INTER_LINEAR)
        corners = cv2.cornerMinEigenVal(cv2.GaussianBlur(gray, (0, 0), 1.0), 5)

        # Local maxima, away from the border where descriptors are unreliable.
        peaks = (corners == cv2.dilate(corners, np.ones((9, 9)))) & (corners > 1e-3 * corners.max())
        peaks[:8], peaks[-8:], peaks[:, :8], peaks[:, -8:] = False, False, False, False
        y, x = np.nonzero(peaks)
        best = np.argsort(-corners[y, x] * full_trust[y, x], kind="stable")[: self.count]
        pixels = np.column_stack([x[best], y[best]]).astype(np.float32)

        if not len(pixels):
            return pixels.reshape(-1, 2), np.empty((0, MOE_DIM), np.float16), MoeOutput(router, trust)

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 10, 0.03)
        # reshape, not [:, None]: OpenCV rejects the zero stride of a new axis.
        pixels = cv2.cornerSubPix(gray, pixels.reshape(-1, 1, 2).copy(), (3, 3), (-1, -1), criteria)[:, 0]

        with torch.no_grad():
            sampled = sample_map(maps["desc"][0].float(), torch.from_numpy(pixels).cuda(), (height, width))
            sampled = torch.nn.functional.normalize(sampled, dim=1)

        return pixels, sampled.cpu().numpy().astype(np.float16), MoeOutput(router, trust)


def fuse(
    orb: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    moe: tuple[np.ndarray, np.ndarray, MoeOutput] | None,
    image_size: tuple[int, int],
) -> Features:
    """Concatenate both feature sets and keep track of where each came from."""
    pixels, sigma, source = [], [], []
    orb_descriptors, moe_descriptors = np.empty((0, 32), np.uint8), np.empty((0, MOE_DIM), np.float16)
    output = None

    if orb is not None:
        pixels.append(orb[0])
        sigma.append(orb[1])
        source.append(np.full(len(orb[0]), ORB, np.uint8))
        orb_descriptors = orb[2]

    if moe is not None:
        pixels.append(moe[0])
        sigma.append(np.full(len(moe[0]), MOE_SIGMA_PX, np.float32))
        source.append(np.full(len(moe[0]), MOE, np.uint8))
        moe_descriptors, output = moe[1], moe[2]

    fused = np.concatenate(pixels)
    trust = np.ones(len(fused), np.float32)

    if output is not None and len(fused):
        width, height = image_size
        rows, columns = output.trust.shape
        row = np.clip(fused[:, 1] * rows / height, 0, rows - 1).astype(int)
        column = np.clip(fused[:, 0] * columns / width, 0, columns - 1).astype(int)
        trust = output.trust[row, column].astype(np.float32)

    return Features(
        fused, np.concatenate(source), np.concatenate(sigma), trust, orb_descriptors, moe_descriptors, output
    )
