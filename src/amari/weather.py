"""Synthetic weather renderers and image augmentation.

Ported unchanged from the project notebook ``acdc_moe_v3_gsslam.ipynb``
(section 3). Each renderer returns the image, a condition map and a map of
transient occluders. The last two serve as training targets for the MoE.
"""

from __future__ import annotations

import cv2
import numpy as np

WEATHERS = ["fog", "night", "rain", "snow"]


def rand_crop_resize(img, rng, scale, out_hw):
    H, W = img.shape[:2]
    oh, ow = out_hw
    ar = ow / oh
    s = rng.uniform(*scale)
    ch = int(round(H * s))
    cw = int(round(ch * ar))
    if cw > W:
        cw, ch = W, int(round(W / ar))
    y0 = int(rng.integers(0, H - ch + 1))
    x0 = int(rng.integers(0, W - cw + 1))
    return cv2.resize(img[y0 : y0 + ch, x0 : x0 + cw], (ow, oh), interpolation=cv2.INTER_AREA)


def center_resize(img, out_hw):
    oh, ow = out_hw
    return cv2.resize(center_crop_to_aspect(img, ow / oh), (ow, oh), interpolation=cv2.INTER_AREA)


def random_homography(h, w, rng, strength=1.0):
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    c = corners - np.array([(w - 1) / 2, (h - 1) / 2], np.float32)
    s = rng.uniform(1 - 0.15 * strength, 1 + 0.15 * strength)
    a = np.deg2rad(rng.uniform(-10, 10) * strength)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    c = (c * s) @ R.T
    c += np.array([(w - 1) / 2, (h - 1) / 2]) + rng.uniform(-0.08, 0.08, 2) * [w, h] * strength
    c += rng.uniform(-0.08, 0.08, (4, 2)) * [w, h] * strength
    return cv2.getPerspectiveTransform(corners, c.astype(np.float32)).astype(np.float32)


def warp(img, Hm, out_hw):
    oh, ow = out_hw
    return cv2.warpPerspective(
        img, Hm, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )


def warp_valid(Hm, out_hw):
    oh, ow = out_hw
    v = warp(np.ones((oh, ow), np.uint8), Hm, out_hw)
    return cv2.erode(v, np.ones((5, 5), np.uint8)).astype(np.float32)


def photometric(img, rng, strength=1.0):
    img = img * rng.uniform(1 - 0.25 * strength, 1 + 0.25 * strength) + rng.uniform(-0.06, 0.06) * strength
    m = img.mean()
    img = (img - m) * rng.uniform(1 - 0.3 * strength, 1 + 0.3 * strength) + m
    img = np.clip(img, 0, 1) ** rng.uniform(1 - 0.2 * strength, 1 + 0.25 * strength)
    if rng.random() < 0.3 * strength:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    img = img + rng.normal(0, rng.uniform(0, 0.02 * strength), img.shape)
    return np.clip(img, 0, 1).astype(np.float32)


def smooth_field(h, w, rng, cells=6):
    small = rng.random((cells, max(2, int(cells * w / h)))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def synth_fog(img, rng, prm=None, depth=None):
    # prm: random generator for the weather *parameters* (kept fixed over a video sequence)
    # rng: random generator for per-frame randomness. In training both are the same.
    p = prm if prm is not None else rng
    h, w = img.shape[:2]

    if depth is not None:
        # Real depth is available (TUM RGB-D): fog then follows the true scene geometry.
        # Missing depth (0) is treated as "far away".
        d = depth.astype(np.float32).copy()
        d[d <= 0] = d.max() if d.max() > 0 else 5.0
        depth = np.clip(d / 5.0, 0, 1)
    else:
        # No depth (ACDC): use a ground-plane prior, far at the horizon, near at the bottom.
        horizon = p.uniform(0.3, 0.55) * h
        y = np.arange(h, dtype=np.float32)[:, None]
        below = np.clip((y - horizon) / (h - horizon), 1e-3, 1.0)
        inv_depth = np.where(y > horizon, below * 8 + 0.15, 0.15)
        depth = (1.0 / inv_depth) / (1.0 / 0.15)  # in (0, 1], sky = 1
        depth = np.broadcast_to(depth, (h, w)) * (0.85 + 0.3 * smooth_field(h, w, p))

    beta = p.uniform(1.0, 4.5)  # fog density
    t = np.exp(-beta * depth).astype(np.float32)  # transmission: 1 = clear, 0 = fully fogged
    A = p.uniform(0.7, 0.95) * np.array(
        [1.0, p.uniform(0.97, 1.02), p.uniform(0.97, 1.05)]
    )  # airlight colour

    out = img * t[..., None] + A * (1 - t[..., None])
    return out.astype(np.float32), (1 - t), np.zeros((h, w), np.float32)


def synth_night(img, rng, prm=None):
    p = prm if prm is not None else rng
    h, w = img.shape[:2]

    lin = img**2.2  # undo display gamma -> roughly linear light
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy, xx = yy / h, xx / w

    # headlight cone + low exposure + warm street-light tint
    cone = np.exp(-((xx - 0.5) ** 2 / 0.12 + (yy - 1.0) ** 2 / 0.25))
    gain = p.uniform(0.04, 0.25)
    illum = gain * (0.35 + 0.65 * cone * p.uniform(0.5, 1.5))
    tint = np.array([1.0, p.uniform(0.8, 0.95), p.uniform(0.55, 0.85)], np.float32)
    dark = lin * tint * illum[..., None]

    # glare from light sources (positions come from p, so lamps stay put over a sequence)
    glare = np.zeros((h, w), np.float32)
    for _ in range(int(p.integers(0, 5))):
        cy, cx = p.uniform(0.15, 0.6) * h, p.uniform(0, 1) * w
        r, amp = p.uniform(1.5, 10), p.uniform(0.05, 0.4)
        d2 = (yy * h - cy) ** 2 + (xx * w - cx) ** 2
        glare += amp * np.exp(-d2 / (2 * r * r)) + 0.15 * amp * np.exp(-d2 / (2 * (3 * r) ** 2))
    dark = dark + glare[..., None] * np.array([1.0, 0.92, 0.75], np.float32)

    # sensor noise: shot noise (depends on signal) + read noise. New noise every frame (rng).
    k, read = p.uniform(0.0005, 0.004), p.uniform(0.001, 0.006)
    sigma = np.sqrt(k * np.clip(dark, 0, None) + read**2)
    noisy = dark + rng.standard_normal(dark.shape).astype(np.float32) * sigma

    # Camera auto-exposure: real night frames are gained up (amplifying noise), not pitch black.
    exposure = p.uniform(0.04, 0.15) / max(float(np.median(dark)), 1e-4)
    out = np.clip(noisy * exposure, 0, 1) ** (1 / 2.2)

    nsr = np.clip(sigma.mean(2) / (dark.mean(2) + 1e-3) / 2.0, 0, 1)  # noise-to-signal ratio
    return out.astype(np.float32), nsr.astype(np.float32), np.zeros((h, w), np.float32)


def _line_kernel(length, angle_deg):
    """A normalised line-shaped blur kernel (used for rain streaks / motion blur)."""
    k = np.zeros((length, length), np.float32)
    c = (length - 1) / 2
    dx, dy = np.sin(np.deg2rad(angle_deg)) * c, np.cos(np.deg2rad(angle_deg)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return k / max(k.sum(), 1)


def synth_rain(img, rng, prm=None):
    p = prm if prm is not None else rng
    h, w = img.shape[:2]

    # random drop positions (new every frame) blurred along the fall direction (fixed per sequence)
    seeds = (rng.random((h, w)) < p.uniform(0.002, 0.012)).astype(np.float32)
    seeds *= rng.uniform(0.5, 1.0, (h, w)).astype(np.float32)
    length = int(p.integers(9, 31)) | 1  # "| 1" makes the length odd
    streak = cv2.filter2D(seeds, -1, _line_kernel(length, p.uniform(-25, 25)))
    streak = np.clip(streak * length * 0.5, 0, 1)

    alpha = streak * p.uniform(0.4, 0.8)
    veil = p.uniform(0.0, 0.15)
    out = img * (1 - alpha[..., None]) + alpha[..., None] * p.uniform(0.75, 0.95)
    out = out * (1 - veil) + veil * 0.7
    out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), p.uniform(0.3, 0.8))
    return out, alpha.astype(np.float32), (alpha > 0.05).astype(np.float32)


def synth_snow(img, rng, prm=None):
    p = prm if prm is not None else rng
    h, w = img.shape[:2]

    # two layers of flakes: many small ones and a few big ones
    alpha = np.zeros((h, w), np.float32)
    for density, sig in [
        (p.uniform(1e-3, 4e-3), p.uniform(0.7, 1.5)),
        (p.uniform(1e-4, 6e-4), p.uniform(2.0, 4.0)),
    ]:
        seeds = (rng.random((h, w)) < density).astype(np.float32)
        flakes = cv2.GaussianBlur(seeds, (0, 0), sig) * (2 * np.pi * sig * sig)
        alpha = np.maximum(alpha, np.clip(flakes * p.uniform(0.7, 1.0), 0, 1))

    if p.random() < 0.5:  # falling flakes get a little motion blur
        alpha = cv2.filter2D(alpha, -1, _line_kernel(int(p.integers(3, 9)) | 1, p.uniform(-40, 40)))
        alpha = np.clip(alpha * 1.5, 0, 1)

    veil = p.uniform(0.05, 0.2)
    out = img * (1 - alpha[..., None]) + alpha[..., None] * p.uniform(0.85, 1.0)
    out = out * (1 - veil) + veil * 0.9
    return out.astype(np.float32), alpha, (alpha > 0.1).astype(np.float32)


SYNTH = [synth_fog, synth_night, synth_rain, synth_snow]  # index == weather index


def weather_frame(image, weather, seed, index, depth=None):
    """Render weather onto one video frame.

    Weather parameters depend on ``seed`` only and so stay fixed over the
    sequence, while drops, flakes and noise change with every frame ``index``.

    ``depth`` is used solely to simulate fog the camera would have seen. It is
    never passed on to the SLAM system.
    """
    if weather == "clean":
        return image.copy()

    parameters = np.random.default_rng(seed)
    noise = np.random.default_rng(seed * 100_003 + index)
    extra = {"depth": depth} if weather == "fog" else {}
    rendered, _, _ = SYNTH[WEATHERS.index(weather)](image, noise, prm=parameters, **extra)
    return np.clip(rendered, 0, 1).astype(np.float32)
