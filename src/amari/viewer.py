"""One Rerun recording of the complete system.

Frontend and backend ran one after the other. Because both are tied to the same
frame ids and timestamps, the recording shows them as one pipeline. The
summary panel states that this is a replay.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import rerun as rr
import rerun.blueprint as rrb

from .config import DatasetConfig
from .dataset import TumSequence
from .frontend.features import MOE, ORB
from .records import RecordReader
from .tracking import final_metrics, per_frame_series

APPLICATION_ID = "amari_slam"
JPEG_QUALITY = 75
PREVIEW_SIZE = (320, 240)

ORB_COLOR, MOE_COLOR = [42, 120, 214], [235, 104, 52]
INLIER_COLOR, OUTLIER_COLOR = [27, 175, 122], [227, 73, 72]
ESTIMATE_COLOR, REFERENCE_COLOR, PLAN_COLOR = [42, 120, 214], [140, 140, 140], [237, 161, 0]
REPLACED_COLOR = [178, 110, 230]  # The plan that the current one replaced.
GOAL_COLOR, OBSTACLE_COLOR, FREE_COLOR = [232, 123, 164], [120, 110, 100], [24, 100, 74]

BLUE, ORANGE, GREEN = [57, 135, 229], [217, 89, 38], [25, 158, 112]

# Tab -> plots, each with a title and its curves: (column, name, color). Columns
# are those of ``per_frame_series``. A plot without any data is left out.
PLOTS = {
    "Localization": {
        "position_error": ("Position error (ATE) [m]", [("position_error_m", "position error", BLUE)]),
        "rpe_translation": ("Drift over 1 s (RPE) [m]", [("rpe_translation_m", "RPE translation", BLUE)]),
        "rpe_rotation": ("Drift over 1 s (RPE) [deg]", [("rpe_rotation_deg", "RPE rotation", BLUE)]),
        "reprojection": ("Reprojection RMSE [px]", [("reprojection_rmse_px", "reprojection", BLUE)]),
        "tracking": ("Tracking lost (1 = lost)", [("tracking_lost", "lost", ORANGE)]),
    },
    "Reconstruction": {
        "psnr": ("PSNR [dB]", [("psnr_db_online", "PSNR", BLUE)]),
        "ssim": ("SSIM", [("ssim_online", "SSIM", BLUE)]),
        "lpips": ("LPIPS (lower is better)", [("lpips_online", "LPIPS", BLUE)]),
        "depth": ("Depth RMSE [m]", [("depth_rmse_m_online", "depth RMSE", BLUE)]),
    },
    "Memory": {
        "map": ("Map storage [MB]", [("map_mb", "map", BLUE)]),
        "compression": ("Compression, against unpruned map", [("compression_ratio", "ratio", BLUE)]),
        "map_time": ("Map latency [ms]", [("mapping_ms", "update", GREEN), ("retrieval_ms", "retrieval", ORANGE)]),
    },
    "Performance": {
        "passes": ("Time per frame [ms]", [("frontend_ms", "frontend", BLUE), ("backend_ms", "backend", ORANGE)]),
        "stages": ("Rendering, planning [ms]", [("render_ms", "rendering", BLUE), ("planning_ms", "planning", ORANGE)]),
    },
}

PLAN_REASONS = {
    "initial": "first plan",
    "blocked": "path blocked",
    "off_path": "robot left path",
    "retry": "no path before",
}
SHOWN_EVENTS = 5  # Most recent planner events, newest first.


def write_recording(frontend: Path, backend: Path, output: Path, relay: str | None = None) -> Path:
    """Write the recording for one frontend run and one backend run built on it.

    With the address of a Rerun relay, the frames also go there, no faster than
    the camera took them, so that a viewer shows the run as it unfolds.
    """
    records = RecordReader(frontend)
    manifest = json.loads((backend / "manifest.json").read_text(encoding="utf-8"))
    evaluated = all((directory / "evaluation.json").is_file() for directory in (frontend, backend))
    # Without an evaluation there is nothing to compare with the ground truth.
    table = per_frame_series(frontend, backend) if evaluated else pd.read_csv(backend / "timeline.csv")
    metrics = final_metrics(frontend, backend) if evaluated else {}
    timeline = table.set_index("frame_id")
    plans = {plan["frame_id"]: plan for plan in json.loads((backend / "plans.json").read_text(encoding="utf-8"))}
    sequence = TumSequence(DatasetConfig(**records.manifest["config"]["dataset"]))

    recording = rr.RecordingStream(APPLICATION_ID, recording_id=f"{frontend.name}/{backend.name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sinks = [rr.FileSink(str(output))] + ([rr.GrpcSink(relay)] if relay else [])
    recording.set_sinks(*sinks, default_blueprint=_blueprint(timeline.dropna(axis=1, how="all").columns, metrics))
    _log_static(recording, records, manifest, backend, metrics)

    start = records.frames[0]["timestamp"]
    began = time.monotonic()
    trajectory: list[np.ndarray] = []
    previous: np.ndarray | None = None
    plan: dict[str, Any] | None = None  # The plan in force.
    events: list[str] = []

    for frame, arrays in records:
        frame_id = frame["frame_id"]

        if relay:
            time.sleep(max(0.0, began + frame["timestamp"] - start - time.monotonic()))

        recording.set_time("frame", sequence=frame_id)
        recording.set_time("time", duration=frame["timestamp"] - start)
        image = records.image(frame_id)
        trajectory.append(arrays["pose"][:3, 3])

        _log_frontend(recording, image, arrays, previous)
        _log_pose(recording, arrays["pose"], trajectory, image)
        _log_series(recording, timeline.loc[frame_id])

        if frame_id in plans:
            event = _log_plan(recording, plans[frame_id], plan)
            plan = plans[frame_id]
            events.append(f"{frame['timestamp'] - start:5.1f} s  {event}")
            recording.log("status/planner", rr.TextDocument("\n".join(events[: -SHOWN_EVENTS - 1 : -1])))

        text = _status(frame, arrays, timeline.loc[frame_id], start) + "\n" + _plan_status(plan, len(events))
        recording.log("status/current", rr.TextDocument(text))

        if frame["status"] == "predicted":
            recording.log("status/events", rr.TextLog("tracking failed, pose predicted", level="WARN"))
        if frame_id in manifest["withheld_frames"]:
            _log_render(recording, backend, sequence, frame_id)
        if frame_id in manifest["snapshots"]:
            _log_map(recording, backend / "maps" / f"{frame_id:06d}.npz", manifest["config"]["mapping"]["region_size_m"])

        previous = arrays["pixels"]

    recording.flush()
    recording.disconnect()
    return output


def _log_static(
    recording: rr.RecordingStream, records: RecordReader, manifest: dict[str, Any], backend: Path,
    metrics: dict[str, float],
) -> None:  # fmt: skip
    recording.log("world", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)
    fx, fy, cx, cy = records.intrinsics
    width, height = PREVIEW_SIZE
    sx, sy = width / records.size[0], height / records.size[1]
    recording.log(
        "world/camera/image",
        rr.Pinhole(
            focal_length=[fx * sx, fy * sy], principal_point=[cx * sx, cy * sy], width=width, height=height,
            image_plane_distance=0.15,
        ),
        static=True,
    )  # fmt: skip

    if manifest["goal"]:
        recording.log("world/goal", rr.Points3D([manifest["goal"]], radii=0.05, colors=GOAL_COLOR, labels="goal"),
                      static=True)  # fmt: skip

    for plot, (_, curves) in _all_plots().items():
        for column, name, color in curves:
            recording.log(f"plots/{plot}/{column}", rr.SeriesLines(names=name, colors=[color]), static=True)

    for tab, text in _tables(metrics).items():
        document = rr.TextDocument(text, media_type=rr.MediaType.MARKDOWN)
        recording.log(f"tables/{tab}", document, static=True)

    evaluation = backend / "evaluation.json"

    if evaluation.is_file():
        _log_reference(recording, records, json.loads(evaluation.read_text(encoding="utf-8")))

    recording.log(
        "summary", rr.TextDocument(_summary(records, manifest, metrics), media_type=rr.MediaType.MARKDOWN),
        static=True,
    )  # fmt: skip


def _log_reference(recording: rr.RecordingStream, records: RecordReader, evaluation: dict[str, Any]) -> None:
    """Overlay the ground-truth path. Offline information, hidden from the pipeline."""
    sequence = TumSequence(DatasetConfig(**records.manifest["config"]["dataset"]))
    positions = np.array([pose[:3, 3] for pose in sequence.reference_poses() if pose is not None])
    transform = np.array(evaluation["trajectory_after_revision"]["reference_from_map"])
    inverse = np.linalg.inv(transform)
    path = positions @ inverse[:3, :3].T + inverse[:3, 3]
    recording.log("world/reference_trajectory", rr.LineStrips3D([path], colors=REFERENCE_COLOR, radii=0.003),
                  static=True)  # fmt: skip


def _log_frontend(
    recording: rr.RecordingStream, image: np.ndarray, arrays: dict[str, np.ndarray], previous: np.ndarray | None
) -> None:
    recording.log("frontend/image", rr.Image(image).compress(jpeg_quality=JPEG_QUALITY))
    pixels, source = arrays["pixels"], arrays["source"]

    for name, kind, color in (("orb", ORB, ORB_COLOR), ("moe", MOE, MOE_COLOR)):
        recording.log(f"frontend/image/keypoints_{name}", rr.Points2D(pixels[source == kind], colors=color, radii=2))

    if previous is None:
        return

    # A match is drawn as the motion of the feature since the previous frame.
    matches, inliers = arrays["matches"], arrays["match_inliers"]
    segments = np.stack([previous[matches[:, 0]], pixels[matches[:, 1]]], axis=1)

    for name, rows, color in (("inliers", inliers, INLIER_COLOR), ("outliers", ~inliers, OUTLIER_COLOR)):
        recording.log(f"frontend/image/matches_{name}", rr.LineStrips2D(segments[rows], colors=color, radii=0.7))


def _log_pose(recording: rr.RecordingStream, pose: np.ndarray, trajectory: list[np.ndarray], image: np.ndarray) -> None:
    recording.log("world/camera", rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]))
    preview = cv2.resize(image, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
    recording.log("world/camera/image", rr.Image(preview).compress(jpeg_quality=JPEG_QUALITY))
    recording.log("world/current_position", rr.Points3D([pose[:3, 3]], colors=ESTIMATE_COLOR, radii=0.025))
    recording.log("world/estimated_trajectory", rr.LineStrips3D([trajectory], colors=ESTIMATE_COLOR, radii=0.005))


def _all_plots() -> dict[str, tuple[str, list]]:
    return {name: plot for plots in PLOTS.values() for name, plot in plots.items()}


def _log_series(recording: rr.RecordingStream, row: pd.Series) -> None:
    for plot, (_, curves) in _all_plots().items():
        for column, _, _ in curves:
            value = float(row.get(column, np.nan))

            if np.isfinite(value):
                recording.log(f"plots/{plot}/{column}", rr.Scalars(value))


def _log_render(recording: rr.RecordingStream, backend: Path, sequence: TumSequence, frame_id: int) -> None:
    """Show a withheld frame: reference, render at that time, and their difference."""
    rendered = cv2.cvtColor(cv2.imread(str(backend / "views" / f"{frame_id:06d}_online.png")), cv2.COLOR_BGR2RGB)
    reference = cv2.resize(sequence.clean_image(frame_id), rendered.shape[1::-1], interpolation=cv2.INTER_AREA)
    error = np.abs(reference.astype(np.int16) - rendered).mean(axis=2)
    heat = cv2.applyColorMap(np.clip(error * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    for name, picture in (
        ("reference", reference), ("rendered", rendered), ("error", cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)),
    ):  # fmt: skip
        recording.log(f"rendering/{name}", rr.Image(picture).compress(jpeg_quality=JPEG_QUALITY))


def _log_map(recording: rr.RecordingStream, path: Path, region_size: float) -> None:
    with np.load(path) as data:
        quaternions = data["quats"].astype(np.float32)
        quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
        recording.log(
            "world/gaussians",
            rr.GaussianSplats3D(
                data["means"].astype(np.float32),
                scales=np.exp(data["log_scales"].astype(np.float32)),
                quaternions=quaternions[:, [1, 2, 3, 0]],  # Rerun wants (x, y, z, w).
                colors=np.column_stack([data["colors"], data["opacity"]]),
            ),
        )
        # Orange regions are on the GPU, grey ones are archived in CPU memory.
        centers = data["region_centers"]
        active = data["region_active"] > 0

        if len(centers):
            colors = np.where(active[:, None], MOE_COLOR, REFERENCE_COLOR)
            recording.log(
                "world/regions",
                rr.Boxes3D(
                    centers=centers, half_sizes=np.full((len(centers), 3), region_size / 2), colors=colors,
                    radii=0.002, fill_mode="majorwireframe",
                ),
            )  # fmt: skip

        recording.log("navigation/occupied", rr.Points3D(data["occupied"], colors=OBSTACLE_COLOR, radii=0.035))
        recording.log("navigation/free", rr.Points3D(data["free"], colors=FREE_COLOR, radii=0.006))


def _log_plan(recording: rr.RecordingStream, plan: dict[str, Any], replaced: dict[str, Any] | None) -> str:
    """Draw a new plan next to the one it replaces. Returns a description of the event."""
    found = plan["status"] == "ok"
    before = [replaced["path"]] if replaced and replaced["status"] == "ok" else []

    for space in ("world", "navigation"):
        recording.log(f"{space}/replaced_path", rr.LineStrips3D(before, colors=REPLACED_COLOR, radii=0.01))
        recording.log(
            f"{space}/planned_path", rr.LineStrips3D([plan["path"]] if found else [], colors=PLAN_COLOR, radii=0.012)
        )

    text = f"{PLAN_REASONS[plan['reason']]}: "
    text += f"{plan['length_m']:.2f} m, {plan['planning_ms']:.0f} ms" if found else "no path"
    recording.log("status/events", rr.TextLog(text, level="INFO" if found else "WARN"))
    return text


def _plan_status(plan: dict[str, Any] | None, planned: int) -> str:
    if plan is None:
        return "plan: none yet"
    if plan["status"] != "ok":
        return f"plan {planned}: no path"
    return f"plan {planned}: {plan['length_m']:.2f} m, clearance {plan['clearance_m']:.2f} m"


def _status(frame: dict[str, Any], arrays: dict[str, np.ndarray], row: pd.Series, start: float) -> str:
    x, y, z = arrays["pose"][:3, 3]
    lines = [
        f"frame {frame['frame_id']}   t = {frame['timestamp'] - start:.2f} s   (timestamp {frame['timestamp']:.4f})",
        f"tracking: {frame['status']}, {frame['pose_inliers']} inliers",
        f"position: {x:.2f}, {y:.2f}, {z:.2f}",
        f"map: {row['map_mb'] if 'map_mb' in row else row['map_gpu_mb'] + row['map_cpu_mb']:.2f} MB",
    ]

    if "moe_router" in arrays:
        from .moe.model import ROUTE_NAMES

        best = int(arrays["moe_router"].argmax())
        lines.append(f"expert: {ROUTE_NAMES[best]} ({arrays['moe_router'][best]:.0%})")

    return "\n".join(lines)


# Table -> rows of (metric, label, factor, format).
TABLES = {
    "Localization": [
        ("trajectory/ate_rmse_m", "ATE", 100, "{:.1f} cm"),
        ("trajectory/rpe_translation_m", "RPE, translation", 100, "{:.1f} cm/s"),
        ("trajectory/rpe_rotation_deg", "RPE, rotation", 1, "{:.1f} °/s"),
        ("reprojection/rmse_px", "Reprojection RMSE", 1, "{:.2f} px"),
        ("tracking/tracked_fraction", "Frames tracked", 100, "{:.1f} %"),
        ("tracking/losses", "Tracking losses", 1, "{:.0f}"),
    ],
    "Reconstruction": [
        ("rendering/psnr_db", "PSNR", 1, "{:.1f} dB"),
        ("rendering/ssim", "SSIM", 1, "{:.3f}"),
        ("rendering/lpips", "LPIPS", 1, "{:.3f}"),
        ("depth/rmse_m", "Depth RMSE", 100, "{:.1f} cm"),
        ("depth/coverage", "Depth coverage", 100, "{:.1f} %"),
    ],
    "Memory": [
        ("memory/map_final_mb", "Map storage", 1, "{:.2f} MB"),
        ("memory/compression_ratio", "Compression", 1, "{:.1f}x"),
        ("degradation/ate_rmse_m_change", "ATE change", 100, "{:+.2f} cm (by design)"),
        ("degradation/rpe_translation_m_change", "RPE change", 100, "{:+.2f} cm/s (by design)"),
        ("degradation/psnr_db_change", "PSNR change", 1, "{:+.2f} dB"),
        ("degradation/depth_rmse_m_change", "Depth RMSE change", 100, "{:+.1f} cm"),
    ],
    "Performance": [
        ("performance/frontend_time_s", "Frontend", 1, "{:.0f} s"),
        ("performance/backend_time_s", "Backend", 1, "{:.0f} s"),
        ("performance/end_to_end_time_s", "End to end", 1, "{:.0f} s"),
        ("performance/end_to_end_offline_fps", "Offline throughput", 1, "{:.2f} frames/s"),
    ],
}
NOTES = {
    "Memory": "Changes are against the unpruned map. Tracking does not use the map.",
    "Performance": "Two passes, one after the other. Not real time.",
}


def _tables(metrics: dict[str, float]) -> dict[str, str]:
    """One Markdown table per tab, with the metrics that were measured."""
    tables = {}

    for tab, rows in TABLES.items():
        lines = [
            f"| {label} | {style.format(factor * metrics[name])} |"
            for name, label, factor, style in rows
            if np.isfinite(metrics.get(name, np.nan))
        ]

        if lines:
            tables[tab] = "\n".join([f"| {tab} | |", "|---|---|", *lines]) + f"\n\n{NOTES.get(tab, '')}"

    return tables


def _summary(records: RecordReader, manifest: dict[str, Any], metrics: dict[str, float]) -> str:
    condition = records.manifest["condition"]
    weather = "recorded images" if condition == "clean" else f"synthetic {condition} rendered onto recorded images"
    lines = [
        f"# {records.manifest['sequence']} ({condition})",
        "This is a **replay**. The frontend processed the whole sequence first and the backend then consumed its "
        "records in temporal order. Latencies are per stage and do not show live, concurrent operation.",
        f"Input: {weather}. Features: {records.manifest['config']['frontend']['features']}. "
        f"Map: {manifest['config']['mapping']['storage']}, {manifest['config']['mapping']['policy']}.",
        "The grey path is ground truth, aligned afterwards. The pipeline never saw it.",
        "The plots score each withheld frame when it arrives; the tables score the final map.",
        *_tables(metrics).values(),
    ]
    return "\n\n".join(lines)


def _metric_tabs(columns: list[str], tables: dict[str, str]) -> rrb.Tabs:
    """One tab per group, holding its plots and, below them, its table."""
    tabs = []

    for tab, plots in PLOTS.items():
        views, shares = [], []

        for name, (title, curves) in plots.items():
            if any(column in columns for column, _, _ in curves):
                # A title replaces the legend of a plot with a single curve.
                legend = rrb.PlotLegend(visible=len(curves) > 1)
                views.append(rrb.TimeSeriesView(origin=f"plots/{name}", name=title, plot_legend=legend))
                shares.append(1.0)

        # The localization plots need the height. Their totals are in the summary.
        if tab in tables and tab != "Localization":
            views.append(rrb.TextDocumentView(origin=f"tables/{tab}", name="Whole run"))
            shares.append(0.3 * (1 + tables[tab].count("\n")))

        if views:
            tabs.append(rrb.Vertical(*views, row_shares=shares, name=tab))

    return rrb.Tabs(*tabs)


def _blueprint(columns: list[str], metrics: dict[str, float]) -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="frontend/image", name="Frontend"),
                rrb.Horizontal(
                    rrb.Spatial2DView(origin="rendering/reference", name="Reference"),
                    rrb.Spatial2DView(origin="rendering/rendered", name="Rendered"),
                    rrb.Spatial2DView(origin="rendering/error", name="Error x4"),
                ),
                row_shares=[3, 1],
            ),
            rrb.Vertical(
                rrb.Spatial3DView(origin="world", name="Map and localization"),
                # The camera pose and goal belong in this view too.
                rrb.Spatial3DView(
                    origin="/", name="Navigation",
                    contents=["navigation/occupied", "navigation/free", "navigation/planned_path",
                              "navigation/replaced_path", "world/goal",
                              "world/current_position", "world/estimated_trajectory"],
                ),  # fmt: skip
                row_shares=[3, 2],
            ),
            rrb.Vertical(
                rrb.Tabs(
                    rrb.TextDocumentView(origin="status/current", name="Current frame"),
                    rrb.TextDocumentView(origin="summary", name="Summary"),
                    rrb.TextLogView(origin="status/events", name="Log"),
                ),
                rrb.TextDocumentView(origin="status/planner", name="Planner events"),
                _metric_tabs(list(columns), _tables(metrics)),
                row_shares=[1.3, 1.1, 4.6],
            ),
            column_shares=[4, 4, 3],
        ),
        rrb.TimePanel(timeline="time", state="collapsed"),
        collapse_panels=True,
    )
