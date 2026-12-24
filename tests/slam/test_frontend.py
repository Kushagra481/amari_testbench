"""Tracking on a synthetic textured scene with a known camera path."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from amari.config import FrontendConfig, InformationConfig, config_from_dict
from amari.frontend.features import MOE, MOE_DIM, ORB, Features, OrbExtractor, fuse
from amari.frontend.matching import epipolar_inliers, match_frames, match_projected
from amari.frontend.tracker import Tracker, _fair_order
from amari.information import analyse
from amari.poses import invert
from amari_testbench.errors import ConfigError

from .conftest import INTRINSICS, make_pose

SIZE = (640, 480)
MATRIX = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


@pytest.fixture(scope="module")
def texture() -> np.ndarray:
    """A large image with corners at several scales."""
    rng = np.random.default_rng(1)
    image = np.full((1200, 1600), 128, np.uint8)

    for _ in range(2500):
        x, y = rng.integers(0, [1600, 1200])
        w, h = rng.integers(6, 60, 2)
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(0, 256)), -1)

    return cv2.GaussianBlur(image, (0, 0), 0.8)


def render(texture: np.ndarray, T_wc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """View of a plane at z = 2 that carries the texture. Returns RGB and true depth."""
    metres_per_pixel = 2.0 / 500
    plane = np.array([[metres_per_pixel, 0, -800 * metres_per_pixel], [0, metres_per_pixel, -600 * metres_per_pixel],
                      [0, 0, 0], [0, 0, 1]])  # fmt: skip
    plane[2] = [0, 0, 2.0]
    T_cw = invert(T_wc)
    homography = MATRIX @ (T_cw @ plane)[:3]
    gray = cv2.warpPerspective(texture, homography, SIZE)
    y, x = np.mgrid[0:480, 0:640]
    rays = np.stack([(x - 320) / 500, (y - 240) / 500, np.ones_like(x, float)], -1) @ T_wc[:3, :3].T
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), (2.0 - T_wc[2, 3]) / rays[..., 2]


def path(count: int) -> list[np.ndarray]:
    return [make_pose([0.0, 0.004 * i, 0.002 * i], [0.012 * i, 0.004 * i, 0.005 * i]) for i in range(count)]


def orb_features(image: np.ndarray) -> Features:
    return fuse(OrbExtractor(800)(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)), None, SIZE)


def run_tracker(texture, poses, **settings):
    """Track the rendered path. The depth oracle has a per-image scale error, as networks do."""
    depths: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(0)

    def estimate(image):
        return depths[id(image)] * rng.uniform(0.9, 1.1) if len(tracker.keyframes) else depths[id(image)]

    config = FrontendConfig(features="orb", **settings)
    tracker = Tracker(config, INTRINSICS, SIZE, estimate)
    results = []

    for index, pose in enumerate(poses):
        image, depth = render(texture, pose)
        depths[id(image)] = depth
        results.append(tracker.process(index, image, orb_features(image)))

    return tracker, results


def test_tracker_follows_a_known_path(texture):
    poses = path(30)
    _, results = run_tracker(texture, poses)
    errors = [np.linalg.norm(result.pose[:3, 3] - pose[:3, 3]) for result, pose in zip(results, poses)]

    assert [result.status for result in results] == ["initialized"] + ["tracked"] * 29
    assert max(errors) < 0.015  # Camera moved 0.4 m at 2 m distance.
    assert any(result.revised_frames for result in results)


def test_tracker_is_deterministic(texture):
    first, second = (run_tracker(texture, path(8))[1] for _ in range(2))

    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.pose, b.pose)
        np.testing.assert_array_equal(a.landmark_ids, b.landmark_ids)


def test_tracker_survives_a_blank_image(texture):
    """Tracking failure is reported, does not crash, and tracking resumes."""
    poses = path(12)
    config = FrontendConfig(features="orb")
    tracker = Tracker(config, INTRINSICS, SIZE, lambda image: np.full((480, 640), 2.0))
    statuses = []

    for index, pose in enumerate(poses):
        image, _ = render(texture, pose)
        image = np.full_like(image, 90) if index == 6 else image
        statuses.append(tracker.process(index, image, orb_features(image)).status)

    assert statuses[6] == "predicted"
    assert statuses[7:].count("tracked") >= 4


def test_online_pose_is_not_changed_by_later_frames(texture):
    short = run_tracker(texture, path(9))[1]
    long = run_tracker(texture, path(14))[1]

    for a, b in zip(short, long):
        np.testing.assert_array_equal(a.pose, b.pose)


def test_ransac_rejects_wrong_matches(texture):
    images = [render(texture, pose)[0] for pose in (path(8)[0], path(8)[7])]
    first, second = (orb_features(image) for image in images)
    config = FrontendConfig(features="orb")
    matches = match_frames(first, second, config)
    wrong = matches.copy()[:40]
    wrong[:, 1] = np.random.default_rng(0).permutation(len(second))[:40]
    inliers = epipolar_inliers(first, second, np.concatenate([matches, wrong]), INTRINSICS, 1.5)

    assert len(matches) > 100
    assert inliers[: len(matches)].mean() > 0.9
    assert inliers[len(matches) :].mean() < 0.3


def moe_only(pixels, descriptors) -> Features:
    count = len(pixels)
    return Features(np.asarray(pixels, np.float32), np.full(count, MOE, np.uint8), np.ones(count, np.float32),
                    np.ones(count, np.float32), np.empty((0, 32), np.uint8), descriptors)  # fmt: skip


def test_moe_matching_is_mutual_and_local(rng):
    descriptors = rng.normal(size=(5, MOE_DIM)).astype(np.float32)
    descriptors /= np.linalg.norm(descriptors, axis=1, keepdims=True)
    pixels = np.array([[100, 100], [200, 100], [300, 100], [400, 100], [500, 100]], float)
    moved = pixels + 5
    moved[4] += 300  # Same descriptor, impossible displacement.
    order = [3, 1, 4, 0, 2]
    matches = match_frames(
        moe_only(pixels, descriptors.astype(np.float16)),
        moe_only(moved[order], descriptors[order].astype(np.float16)),
        FrontendConfig(),
    )
    assert sorted(map(tuple, matches.tolist())) == [(0, 3), (1, 1), (2, 4), (3, 0)]


def test_projected_matching_respects_source_radius_and_uniqueness(rng):
    orb = rng.integers(0, 256, (2, 32), np.uint8)
    moe = np.zeros((1, MOE_DIM), np.float16)
    moe[0, 0] = 1
    features = Features(np.array([[50, 50], [80, 50], [50, 50]], np.float32), np.array([ORB, ORB, MOE], np.uint8),
                        np.ones(3, np.float32), np.ones(3, np.float32), orb, moe)  # fmt: skip
    # Landmarks: ORB near feature 0, a duplicate of it, MoE near feature 2, ORB far from feature 1.
    pixels = np.array([[52, 50], [51, 50], [53, 50], [120, 50]], float)
    source = np.array([ORB, ORB, MOE, ORB], np.uint8)
    landmark_orb = np.stack([orb[0], orb[0], orb[0], orb[1]])
    pairs = match_projected(pixels, source, landmark_orb, np.tile(moe, (4, 1)), features, np.ones(3, bool), 10.0,
                            FrontendConfig())  # fmt: skip
    assert sorted(feature for _, feature in pairs.tolist()) == [0, 2]
    assert [row for row, feature in pairs.tolist() if feature == 2] == [2]


def test_fusion_keeps_provenance(rng):
    from amari.frontend.features import MoeOutput

    orb = np.array([[10, 10]], np.float32), np.ones(1, np.float32), np.zeros((1, 32), np.uint8)
    trust = np.zeros((60, 80), np.float32)
    trust[:, 40:] = 1.0
    moe = np.array([[600, 100], [20, 100]], np.float32), np.zeros((2, MOE_DIM), np.float16), MoeOutput(np.ones(5), trust)
    fused = fuse(orb, moe, SIZE)

    assert fused.source.tolist() == [ORB, MOE, MOE] and fused.num_orb == 1
    assert fused.trust.tolist() == [0, 1, 0]
    # Low trust reduces the weight but never removes a measurement.
    assert fused.weights[2] == pytest.approx(0.25 * fused.weights[1])


def test_new_landmarks_are_shared_between_sources(rng):
    source = np.repeat([ORB, MOE], [200, 100]).astype(np.uint8)
    weights = np.where(source == ORB, 10.0, 1.0) + rng.uniform(0, 0.1, 300)
    chosen = _fair_order(weights, source)[:90]
    assert (source[chosen] == ORB).sum() == 60
    for kind in (ORB, MOE):  # The best of each source are chosen.
        picked = weights[chosen][source[chosen] == kind]
        assert picked.min() >= np.sort(weights[source == kind])[-len(picked)]


def test_moe_extractor_output(texture, tmp_path, needs_gpu):
    """Keypoints follow the image content, whatever the network weights are."""
    import torch

    from amari.frontend.features import MoeExtractor
    from amari.moe.model import WeatherMoE

    torch.manual_seed(0)
    torch.save({"model": WeatherMoE(pretrained=False).state_dict()}, tmp_path / "moe.pth")
    extractor = MoeExtractor(tmp_path / "moe.pth", 300)
    gray = texture[200:680, 200:840]
    shifted = texture[200:680, 208:848]
    pixels, descriptors, output = extractor(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), gray)
    moved = extractor(cv2.cvtColor(shifted, cv2.COLOR_GRAY2RGB), shifted)[0]

    assert 100 < len(pixels) <= 300 and descriptors.shape == (len(pixels), MOE_DIM)
    np.testing.assert_allclose(np.linalg.norm(descriptors.astype(float), axis=1), 1, atol=5e-3)
    assert output.router.sum() == pytest.approx(1, abs=1e-5) and output.trust.shape == (60, 80)
    distances = np.linalg.norm(pixels[:, None] - (moved + [8, 0])[None], axis=2).min(axis=1)
    assert (distances < 0.5).mean() > 0.6

    empty = np.zeros((480, 640), np.uint8)
    assert len(extractor(cv2.cvtColor(empty, cv2.COLOR_GRAY2RGB), empty)[0]) == 0


def test_information_diagnostics():
    config = InformationConfig(min_eigenvalue=1.0, max_condition=100.0)
    good = analyse(np.diag([1.0, 1, 1, 8, 8, 8]), 2.0, config)
    assert good.rank == 6 and good.well_constrained
    assert good.min_eigenvalue == pytest.approx(4.0) and good.condition_number == pytest.approx(2.0)
    assert good.log_det == pytest.approx(np.log(4.0**3 * 8.0**3))

    singular = analyse(np.diag([1.0, 1, 0, 8, 8, 8]), 2.0, config)
    assert singular.rank == 5 and not singular.well_constrained
    assert singular.log_det == -np.inf and singular.condition_number == np.inf
    assert analyse(np.zeros((6, 6)), 1.0, config).rank == 0


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"frontend": {"features": "sift"}}, "features must be one of"),
        ({"backend": {"mapping": {"policy": "no_pruning"}}}, "max_gaussians must be null"),
        ({"backend": {"navigation": {"goal": [1, 2]}}}, "goal must be"),
        ({"backend": {"mapping": {"polcy": "fifo"}}}, "polcy"),
    ],
)
def test_invalid_configuration_is_rejected(raw, message):
    with pytest.raises(ConfigError, match=message):
        config_from_dict(raw)
