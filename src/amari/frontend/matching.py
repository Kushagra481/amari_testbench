"""Stage 3: feature matching between frames and against the landmark map."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..config import FrontendConfig
from .features import MOE, ORB, Features


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance between corresponding rows of two binary descriptor arrays."""
    return np.unpackbits(a ^ b, axis=1).sum(axis=1)


def match_frames(previous: Features, current: Features, config: FrontendConfig) -> np.ndarray:
    """Match consecutive frames. Returns index pairs (M, 2), ORB matches first.

    A match must be the best in both directions. ORB additionally uses the ratio
    test. Neighbouring MoE descriptors are similar by design, so a ratio test
    would reject good matches there; an absolute similarity limit is used.
    """
    pairs = []

    if len(previous.orb_descriptors) and len(current.orb_descriptors) >= 2:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        forward = matcher.knnMatch(previous.orb_descriptors, current.orb_descriptors, k=2)
        backward = matcher.match(current.orb_descriptors, previous.orb_descriptors)
        best_backward = {match.queryIdx: match.trainIdx for match in backward}

        for first, second in forward:
            if (
                first.distance <= config.orb_max_distance
                and first.distance < config.orb_ratio * second.distance
                and best_backward[first.trainIdx] == first.queryIdx
            ):
                pairs.append((first.queryIdx, first.trainIdx))

    matches = np.array(pairs, np.int64).reshape(-1, 2)

    if len(previous.moe_descriptors) and len(current.moe_descriptors):
        similarity = previous.moe_descriptors.astype(np.float32) @ current.moe_descriptors.astype(np.float32).T
        # Far pairs are excluded before looking for the best one.
        offset = previous.pixels[previous.num_orb :, None] - current.pixels[None, current.num_orb :]
        similarity[np.linalg.norm(offset, axis=2) > config.max_displacement_px] = -1.0
        forward, backward = similarity.argmax(axis=1), similarity.argmax(axis=0)
        rows = np.arange(len(forward))
        good = (backward[forward] == rows) & (similarity[rows, forward] >= config.moe_min_similarity)
        moe_pairs = np.column_stack([rows[good] + previous.num_orb, forward[good] + current.num_orb])
        matches = np.concatenate([matches, moe_pairs])

    displacement = np.linalg.norm(previous.pixels[matches[:, 0]] - current.pixels[matches[:, 1]], axis=1)
    return matches[displacement <= config.max_displacement_px]


def epipolar_inliers(
    previous: Features, current: Features, matches: np.ndarray, intrinsics: np.ndarray, threshold_px: float
) -> np.ndarray:
    """Reject matches that no single rigid camera motion explains (RANSAC)."""
    # The five-point model needs a margin of points for the vote to mean anything.
    if len(matches) < 12:
        return np.zeros(len(matches), bool)

    fx, fy, cx, cy = intrinsics
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    cv2.setRNGSeed(0)
    _, mask = cv2.findEssentialMat(
        previous.pixels[matches[:, 0]].astype(np.float64),
        current.pixels[matches[:, 1]].astype(np.float64),
        matrix,
        method=cv2.USAC_MAGSAC,
        prob=0.999,
        threshold=threshold_px,
    )
    return np.zeros(len(matches), bool) if mask is None else mask.ravel().astype(bool)


def match_projected(
    pixels: np.ndarray,
    source: np.ndarray,
    orb_descriptors: np.ndarray,
    moe_descriptors: np.ndarray,
    features: Features,
    available: np.ndarray,
    radius_px: float,
    config: FrontendConfig,
) -> np.ndarray:
    """Match projected landmarks to nearby features. Returns (landmark row, feature) pairs.

    Landmark descriptors have one row per landmark in both arrays; only the row
    in the array of the landmark's own source is used.
    """
    results = []

    for kind in (ORB, MOE):
        landmarks = np.flatnonzero(source == kind)
        candidates = np.flatnonzero((features.source == kind) & available)

        if not len(landmarks) or not len(candidates):
            continue

        near = cKDTree(features.pixels[candidates]).query_ball_point(pixels[landmarks], radius_px)
        counts = np.array([len(item) for item in near])

        if not counts.sum():
            continue

        left = np.repeat(landmarks, counts)
        right = candidates[np.concatenate([item for item in near if item]).astype(int)]

        if kind == ORB:
            cost = hamming(orb_descriptors[left], features.orb_descriptors[right]).astype(np.float64)
            accepted = cost <= config.orb_max_distance
        else:
            descriptors = features.moe_descriptors[right - features.num_orb].astype(np.float32)
            cost = 1.0 - np.einsum("ij,ij->i", moe_descriptors[left].astype(np.float32), descriptors)
            accepted = cost <= 1.0 - config.moe_min_similarity

        # Greedy assignment by descriptor cost: each landmark and feature at most once.
        order = np.flatnonzero(accepted)
        order = order[np.argsort(cost[order], kind="stable")]
        used_left: set[int] = set()
        used_right: set[int] = set()

        for row in order:
            a, b = int(left[row]), int(right[row])

            if a not in used_left and b not in used_right:
                used_left.add(a)
                used_right.add(b)
                results.append((a, b))

    return np.array(results, np.int64).reshape(-1, 2)
