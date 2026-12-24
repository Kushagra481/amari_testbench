"""Single-image depth from a pretrained network.

A single camera cannot observe absolute scale. The network supplies an
approximate metric scale and a depth for new landmarks and Gaussians, using
nothing but the RGB image. Sensor depth is never involved.
"""

from __future__ import annotations

import cv2
import numpy as np


class DepthEstimator:
    """Depth Anything V2 (metric indoor) on the GPU."""

    def __init__(self, name: str) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForDepthEstimation.from_pretrained(name).cuda().eval()
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Return depth in approximate metres, same size as the image."""
        import torch

        inputs = self.processor(images=image, return_tensors="pt").to("cuda")

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            depth = self.model(**inputs).predicted_depth[0].float().cpu().numpy()

        return cv2.resize(depth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
