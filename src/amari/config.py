"""Configuration of the SLAM pipeline.

Frontend and backend have separate configurations because they run in separate
passes: changing a backend setting must not invalidate stored frontend records.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from amari_testbench.config import build_section, read_yaml_mapping
from amari_testbench.errors import ConfigError

REPOSITORY = Path(__file__).resolve().parents[2]

FEATURE_MODES = ("orb", "moe", "orb_moe")
PRUNING_POLICIES = ("no_pruning", "fifo", "opacity", "information_aware")
STORAGE_MODES = ("flat", "hierarchical")
CONDITIONS = ("clean", "fog", "night", "rain", "snow")


@dataclass
class DatasetConfig:
    """Which images are processed."""

    path: str = "~/amari/data/tum/rgbd_dataset_freiburg1_desk"
    condition: str = "clean"  # Synthetic weather rendered onto the input.
    weather_seed: int = 0
    first_frame: int = 0
    max_frames: int | None = None
    stride: int = 1

    def __post_init__(self) -> None:
        _choice("dataset.condition", self.condition, CONDITIONS)
        _positive("dataset.stride", self.stride)


@dataclass
class FrontendConfig:
    """Feature extraction, tracking and local bundle adjustment."""

    features: str = "orb_moe"
    moe_checkpoint: str = "checkpoints/moe_tum_fr3.pth"
    depth_model: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    seed: int = 0

    # Features per frame and extractor.
    orb_features: int = 1500
    moe_features: int = 800

    # Matching.
    orb_max_distance: int = 64  # Hamming distance out of 256 bits.
    orb_ratio: float = 0.8
    moe_min_similarity: float = 0.6
    max_displacement_px: float = 90.0
    epipolar_threshold_px: float = 1.5
    projection_radius_px: float = 10.0

    # Pose estimation.
    pnp_threshold_px: float = 4.0
    huber_px: float = 1.5
    min_pose_inliers: int = 15

    # Keyframes and landmarks.
    keyframe_max_gap: int = 6
    keyframe_min_tracked_ratio: float = 0.6
    max_new_landmarks: int = 600
    ba_window: int = 12
    ba_iterations: int = 8
    # One unit of log-depth error counts like this many pixels. Kept small: the
    # network is only meant to hold the scale, not to shape the geometry.
    depth_prior_scale: float = 1.0

    def __post_init__(self) -> None:
        _choice("frontend.features", self.features, FEATURE_MODES)
        _positive("frontend.ba_window", self.ba_window)


@dataclass
class InformationConfig:
    """Thresholds that turn information diagnostics into mapping decisions."""

    enabled: bool = True
    # The inverse square root of the smallest eigenvalue is the standard deviation
    # of the least certain direction, for pixel noise of 1 px. 1e4 allows 0.01:
    # 1 % of the scene depth in translation, or 0.01 rad in rotation.
    min_eigenvalue: float = 1.0e4
    max_condition: float = 1.0e4


@dataclass
class MappingConfig:
    """Gaussian initialization, optimization and memory management."""

    downscale: int = 2
    iterations: int = 40
    window: int = 6  # Most recent keyframes that are optimized jointly.
    replay: int = 2  # Older keyframes mixed in to prevent forgetting.
    new_gaussians: int = 6000  # Upper limit per keyframe.
    pixels_per_gaussian: float = 8.0  # Uncovered area that one new Gaussian fills.
    alpha_threshold: float = 0.9
    ssim_weight: float = 0.2
    depth_weight: float = 0.05
    use_trust: bool = True  # Weight pixels by the MoE trust map, if available.

    storage: str = "hierarchical"
    region_size_m: float = 0.5
    policy: str = "information_aware"
    max_gaussians: int | None = 40_000  # Budget on active plus archived.
    min_opacity: float = 0.02  # Below this, a Gaussian is removed (except by no_pruning).

    def __post_init__(self) -> None:
        _choice("mapping.storage", self.storage, STORAGE_MODES)
        _choice("mapping.policy", self.policy, PRUNING_POLICIES)
        _positive("mapping.pixels_per_gaussian", self.pixels_per_gaussian)
        _positive("mapping.region_size_m", self.region_size_m)

        if (self.policy == "no_pruning") != (self.max_gaussians is None):
            raise ConfigError("mapping.max_gaussians must be null for no_pruning, and set for every other policy")


@dataclass
class NavigationConfig:
    """Occupancy map and planner. Lengths are in map units, roughly metres."""

    voxel_size_m: float = 0.08
    robot_radius_m: float = 0.12
    max_range_m: float = 3.5
    ray_stride: int = 6  # Cast one ray per this many pixels in each direction.
    # Cost factor of unseen cells. They are traversable, since the robot must
    # be able to explore, but the planner prefers space known to be free.
    unknown_cost: float = 3.0
    # Goal in the map frame, or "home" for the pose of the first frame.
    goal: Any = "home"
    # incremental: use the latest map. static: freeze it after static_fraction.
    map_mode: str = "incremental"
    static_fraction: float = 0.25
    replan_distance_m: float = 0.25

    def __post_init__(self) -> None:
        _choice("navigation.map_mode", self.map_mode, ("incremental", "static"))
        is_point = isinstance(self.goal, list) and len(self.goal) == 3

        if self.goal != "home" and not is_point:
            raise ConfigError('navigation.goal must be "home" or a list of three coordinates')


@dataclass
class BackendConfig:
    """Everything the second pass depends on, apart from the frontend records."""

    seed: int = 0
    information: InformationConfig = field(default_factory=InformationConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    # Every n-th frame is withheld from mapping and used to test rendering.
    holdout_every: int = 10
    # Hard limits. Exceeding one stops the run instead of slowing the computer down.
    gpu_memory_limit_mb: int = 4096
    cpu_memory_limit_mb: int = 6144


@dataclass
class AmariConfig:
    """Root configuration."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    frontend: FrontendConfig = field(default_factory=FrontendConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    runs_dir: str = "runs"


def load_amari_config(path: Path, overrides: list[str] | None = None) -> AmariConfig:
    """Load YAML and apply ``section.key=value`` overrides."""
    raw = read_yaml_mapping(path)

    for override in overrides or []:
        _apply_override(raw, override)

    return config_from_dict(raw)


def config_from_dict(raw: dict[str, Any]) -> AmariConfig:
    """Build a validated configuration from nested mappings."""
    backend = dict(raw.get("backend") or {})
    sections = {"information": InformationConfig, "mapping": MappingConfig, "navigation": NavigationConfig}

    for name, cls in sections.items():
        backend[name] = build_section(cls, backend.get(name) or {}, f"backend.{name}")

    values = {
        **raw,
        "dataset": build_section(DatasetConfig, raw.get("dataset") or {}, "dataset"),
        "frontend": build_section(FrontendConfig, raw.get("frontend") or {}, "frontend"),
        "backend": build_section(BackendConfig, backend, "backend"),
    }
    return build_section(AmariConfig, values, "config")


def fingerprint(*sections: Any, code: tuple[str, ...]) -> str:
    """Return a short hash of settings and of the code that interprets them.

    Without the code, a stored run would be reused after a bug fix.

    Args:
        code: Glob patterns relative to the repository root.
    """
    digest = hashlib.sha256(json.dumps([asdict(section) for section in sections], sort_keys=True).encode())

    for path in sorted({path for pattern in code for path in REPOSITORY.glob(pattern)}):
        # Ignore line endings, which differ between checkouts.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))

    return digest.hexdigest()[:10]


def _apply_override(raw: dict[str, Any], override: str) -> None:
    import yaml

    path, separator, text = override.partition("=")

    if not separator:
        raise ConfigError(f"override '{override}' must have the form section.key=value")

    *parents, key = path.split(".")
    target = raw

    for name in parents:
        target = target.setdefault(name, {})

    # Parsing as YAML yields numbers, booleans, null and lists as expected.
    target[key] = yaml.safe_load(text)


def _choice(name: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ConfigError(f"{name} must be one of {', '.join(allowed)}, got {value!r}")


def _positive(name: str, value: float) -> None:
    if not value > 0:
        raise ConfigError(f"{name} must be > 0, got {value!r}")
