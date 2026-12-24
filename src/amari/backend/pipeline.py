"""Second pass: replay frontend records in temporal order through the backend.

At every frame the backend sees only what the frontend had produced up to that
frame, including pose revisions at the time they were made. The results are thus
the same as if both passes had run interleaved. Reported times are times of the
individual stages, not of a system running live.

    <run>/manifest.json      configuration, provenance, summary
    <run>/timeline.csv       one row per frame
    <run>/plans.json         all planning events
    <run>/views/*.npz        renders of withheld frames, right after they arrive
    <run>/maps/*.npz         snapshots of the map for the viewer
    <run>/final_gaussians.npz, final_occupancy.npz, poses.npz
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import psutil
import torch

from amari_testbench.errors import InputError

from ..config import AmariConfig, fingerprint
from ..information import analyse
from ..poses import invert
from ..records import RecordReader
from .mapper import Mapper
from .navigation import Navigator

# Source files that determine the results.
CODE = ("src/amari/backend/*.py", "src/amari/information.py", "src/amari/poses.py", "cpp/*")

SNAPSHOT_EVERY = 5  # Keyframes between two map snapshots for the viewer.


def backend_directory(config: AmariConfig, records: RecordReader, label: str) -> Path:
    """Directory of a backend run, unique per frontend run and backend settings."""
    name = f"{label}_{fingerprint(config.backend, code=CODE)}"
    return Path(config.runs_dir).expanduser() / "backend" / records.path.name / name


def run_backend(config: AmariConfig, frontend: Path, label: str = "run", force: bool = False) -> Path:
    """Replay a frontend run. Returns the stored result if it already exists."""
    records = RecordReader(frontend)
    records.validate()
    final_directory = backend_directory(config, records, label)

    if final_directory.is_dir() and not force:
        print(f"backend: reusing {final_directory}")
        return final_directory

    directory = final_directory.with_name(final_directory.name + ".partial")

    if directory.exists():
        shutil.rmtree(directory)

    for name in ("views", "maps"):
        (directory / name).mkdir(parents=True)

    replay = _Replay(config, records, directory)

    for index, (frame, arrays) in enumerate(records):
        replay.step(index, frame, arrays)

        if index % 100 == 0:
            print(f"backend: frame {index}/{len(records)}, {len(replay.mapper.store)} Gaussians", flush=True)

    replay.finish(label)

    if final_directory.exists():
        shutil.rmtree(final_directory)

    directory.rename(final_directory)
    return final_directory


class _Replay:
    """State of one backend run."""

    def __init__(self, config: AmariConfig, records: RecordReader, directory: Path) -> None:
        self.config, self.records, self.directory = config.backend, records, directory
        self.process = psutil.Process(os.getpid())
        self._limit_gpu_memory()
        torch.manual_seed(self.config.seed)
        torch.cuda.reset_peak_memory_stats()

        self.mapper = Mapper(self.config.mapping, records.intrinsics, records.size, self.config.seed)
        self.navigator: Navigator | None = None
        self.rows: list[dict[str, Any]] = []
        self.keyframe_poses: dict[int, np.ndarray] = {}  # Latest revision
        self.reference: int | None = None  # Most recent keyframe
        self.relative: dict[int, tuple[int, np.ndarray]] = {}  # frame -> (keyframe, T_kf_frame)
        self.withheld: list[int] = []
        self.snapshots: list[int] = []
        self.started = time.perf_counter()

    def step(self, index: int, frame: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        frame_id, pose = frame["frame_id"], arrays["pose"]
        report = analyse(arrays["information"], float(arrays["median_depth"]), self.config.information)
        withheld = index % self.config.holdout_every == self.config.holdout_every - 1
        is_keyframe = frame["is_keyframe"]
        mapping_ms = render_ms = float("nan")
        changes = {"added": 0, "removed": 0}

        if is_keyframe:
            self.keyframe_poses[frame_id] = pose
            self.reference = frame_id

        revisions = dict(zip(arrays["revised_frames"].tolist(), arrays["revised_poses"]))
        self.keyframe_poses.update(revisions)
        self.mapper.revise(revisions)
        # A frame moves with its keyframe when that one is revised later.
        current = self.keyframe_poses[frame_id] if is_keyframe else pose
        anchor = self.keyframe_poses[self.reference]
        self.relative[frame_id] = (self.reference, invert(anchor) @ current)

        map_changed = False

        if is_keyframe and not withheld:
            reliable = index == 0 or report.well_constrained or not self.config.information.enabled
            # A predicted pose rests on no measurement at all, whatever the settings.
            reliable &= frame["status"] != "predicted"
            depth = self.records.depth(frame_id)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            changes = self.mapper.add_keyframe(
                frame_id, current, self.records.image(frame_id), depth, _trust(arrays), densify=reliable
            )
            torch.cuda.synchronize()
            mapping_ms = 1e3 * (time.perf_counter() - begin)

            if reliable:
                self._update_navigation(index, current, depth)
                map_changed = True

        plan = self.navigator.step(frame_id, current[:3, 3], map_changed) if self.navigator else None

        if withheld:
            render_ms = self._render_withheld(frame_id, current)

        if map_changed and len(self.mapper.views) % SNAPSHOT_EVERY == 1:
            self._snapshot(frame_id)

        self._check_cpu_memory()
        store = self.mapper.store
        active_mb, archived_mb = store.megabytes()
        self.rows.append(
            {
                "frame_id": frame_id,
                "timestamp": frame["timestamp"],
                "status": frame["status"],
                "is_keyframe": is_keyframe,
                "withheld": withheld,
                "frontend_ms": frame["orb_ms"] + frame["moe_ms"] + frame["tracking_ms"],
                "mapping_ms": mapping_ms,
                "render_ms": render_ms,
                "planning_ms": plan.planning_ms if plan else float("nan"),
                "active_gaussians": store.num_active,
                "archived_gaussians": store.num_archived,
                "added": changes["added"],
                "removed": changes["removed"],
                "map_gpu_mb": active_mb,
                "map_cpu_mb": archived_mb,
                "gpu_allocated_mb": torch.cuda.memory_allocated() / 2**20,
                "process_rss_mb": self.process.memory_info().rss / 2**20,
                "info_rank": report.rank,
                "info_min_eigenvalue": report.min_eigenvalue,
                "info_condition": report.condition_number,
                "info_log_det": report.log_det,
                "info_well_constrained": report.well_constrained,
            }
        )

    def finish(self, label: str) -> None:
        """Store everything evaluation and visualization need."""
        store = self.mapper.store
        frame_ids = list(self.relative)
        # Poses after all revisions. For offline evaluation only.
        final = np.array([self.keyframe_poses[k] @ relative for k, relative in self.relative.values()])
        np.savez(self.directory / "poses.npz", frame_ids=np.array(frame_ids), final=final)
        self._save_final_views(dict(zip(frame_ids, final)))
        np.savez(self.directory / "final_gaussians.npz", **store.snapshot())
        self._save_occupancy(self.directory / "final_occupancy.npz")

        table = pd.DataFrame(self.rows)
        table.to_csv(self.directory / "timeline.csv", index=False)
        plans = [
            {**{k: v for k, v in vars(plan).items() if k != "path"}, "path": plan.path.tolist()}
            for plan in (self.navigator.history if self.navigator else [])
        ]
        (self.directory / "plans.json").write_text(json.dumps(plans) + "\n", encoding="utf-8")

        manifest = {
            "label": label,
            "frontend_run": self.records.path.name,
            "sequence": self.records.manifest["sequence"],
            "condition": self.records.manifest["condition"],
            "config": asdict(self.config),
            "goal": self.navigator.goal.tolist() if self.navigator else None,
            "withheld_frames": self.withheld,
            "snapshots": self.snapshots,
            "gaussians": len(store),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_process_rss_mb": round(float(table["process_rss_mb"].max()), 1),
            "wall_time_s": round(time.perf_counter() - self.started, 2),
        }
        (self.directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    # -- Stages -------------------------------------------------------------

    def _update_navigation(self, index: int, pose: np.ndarray, depth: np.ndarray) -> None:
        settings = self.config.navigation

        if self.navigator is None:
            goal = pose[:3, 3].copy() if settings.goal == "home" else np.array(settings.goal, float)
            self.navigator = Navigator(settings, goal)

        if settings.map_mode == "static" and index >= settings.static_fraction * len(self.records):
            self.navigator.frozen = True

        self.navigator.update_map(pose, depth, self.records.intrinsics)

    def _render_withheld(self, frame_id: int, pose: np.ndarray) -> float:
        torch.cuda.synchronize()
        begin = time.perf_counter()
        image, _, _ = self.mapper.render_from(pose)
        elapsed = 1e3 * (time.perf_counter() - begin)
        self.withheld.append(frame_id)
        _write_image(self.directory / "views" / f"{frame_id:06d}_online.png", image)
        return elapsed

    def _save_final_views(self, poses: dict[int, np.ndarray]) -> None:
        for frame_id in self.withheld:
            image, depth, alpha = self.mapper.render_from(poses[frame_id])
            _write_image(self.directory / "views" / f"{frame_id:06d}_final.png", image)
            np.savez_compressed(
                self.directory / "views" / f"{frame_id:06d}_final.npz",
                depth=depth.astype(np.float16), alpha=alpha.astype(np.float16),
            )  # fmt: skip

    def _snapshot(self, frame_id: int) -> None:
        data, regions = self.mapper.store.snapshot(), self.mapper.store.summary()
        occupancy = self.navigator.map
        np.savez_compressed(
            self.directory / "maps" / f"{frame_id:06d}.npz",
            means=data["means"].astype(np.float16),
            quats=data["quats"].astype(np.float16),
            log_scales=data["log_scales"].astype(np.float16),
            colors=(255 / (1 + np.exp(-data["color_logit"]))).astype(np.uint8),
            opacity=(255 / (1 + np.exp(-data["logit_opacity"]))).astype(np.uint8),
            region_centers=regions.centers,
            region_active=regions.active,
            region_archived=regions.archived,
            occupied=occupancy.center(np.argwhere(occupancy.occupied)).astype(np.float32),
            free=occupancy.center(np.argwhere(occupancy.free)).astype(np.float32),
        )
        self.snapshots.append(frame_id)

    def _save_occupancy(self, path: Path) -> None:
        if self.navigator:
            grid = self.navigator.map
            np.savez_compressed(
                path, log_odds=grid.log_odds, observed=grid.observed, origin=grid.origin, voxel=grid.voxel
            )

    # -- Limits -------------------------------------------------------------

    def _limit_gpu_memory(self) -> None:
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, self.config.gpu_memory_limit_mb / total))

    def _check_cpu_memory(self) -> None:
        used = self.process.memory_info().rss / 2**20

        if used > self.config.cpu_memory_limit_mb:
            raise InputError(
                f"the backend uses {used:.0f} MB of RAM, above backend.cpu_memory_limit_mb="
                f"{self.config.cpu_memory_limit_mb}"
            )


def _trust(arrays: dict[str, np.ndarray]) -> np.ndarray | None:
    return arrays.get("moe_trust")


def _write_image(path: Path, image: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
