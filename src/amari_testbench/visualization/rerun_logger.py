"""Write one evaluated run to a Rerun recording (.rrd).

Completed trajectories and clouds are logged once as static data, and each time
series is sent as a single column batch. Nothing is logged again per frame, so
recording size grows linearly with the sequence.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
import rerun as rr
import rerun.blueprint as rrb

from ..evaluation import Evaluation
from ..geometry import transform_points

APPLICATION_ID = "amari_testbench"
TIMELINE = "sequence_time"

GRAY = [156, 156, 156]
BLUE = [51, 140, 237]
ORANGE = [231, 102, 36]

# (entity path, per-frame column, legend label including the unit)
SERIES = (
    ("trajectory/error/translation", "derived_translation_error_m", "translation error (m)"),
    ("trajectory/error/rotation", "derived_rotation_error_deg", "rotation error (deg)"),
    ("memory/active_gaussians", "active_gaussians", "active Gaussians"),
    ("memory/archived_gaussians", "archived_gaussians", "archived Gaussians"),
    ("memory/gpu_usage", "gpu_mem_mb", "GPU (MB)"),
    ("memory/cpu_archive", "cpu_archive_mb", "CPU archive (MB)"),
    ("performance/tracking_latency", "tracking_ms", "tracking (ms)"),
    ("performance/mapping_latency", "mapping_ms", "mapping (ms)"),
    ("performance/memory_manager_latency", "memory_ms", "memory manager (ms)"),
    ("information/retention", "derived_retention_ratio", "retention ratio"),
)


def write_recording(evaluation: Evaluation, path: Path, max_points: int) -> Path:
    """Save the run as a Rerun recording that includes its viewer layout."""
    run = evaluation.run
    recording = rr.RecordingStream(APPLICATION_ID, recording_id=f"{APPLICATION_ID}/{run.name}")
    recording.save(path, default_blueprint=_blueprint())
    recording.send_recording_name(run.name)

    notes = _log_trajectories(recording, evaluation) + _log_maps(recording, evaluation, max_points)
    _log_series(recording, evaluation.per_frame)
    recording.log(
        "summary", rr.TextDocument(_markdown(evaluation, notes), media_type=rr.MediaType.MARKDOWN), static=True
    )

    # Closing the file sink guarantees a complete file before it is uploaded.
    recording.flush()
    recording.disconnect()
    return path


def open_viewer(recordings: list[Path]) -> None:
    """Open recordings in one Rerun viewer and wait until it is closed."""
    subprocess.run([sys.executable, "-m", "rerun", *map(str, recordings)], check=True)


def _log_trajectories(recording: rr.RecordingStream, evaluation: Evaluation) -> list[str]:
    """Log both camera paths in the ground-truth frame."""
    estimated, ground_truth = evaluation.run.trajectory_est, evaluation.run.trajectory_gt
    transform = evaluation.trajectory.t_gt_est

    if ground_truth is not None:
        recording.log(
            "trajectory/ground_truth", rr.LineStrips3D([ground_truth.positions], colors=[GRAY]), static=True
        )

    if estimated is None:
        return ["No estimated trajectory was exported."]

    if transform is None:
        if ground_truth is not None:
            return ["The estimated trajectory is hidden because it could not be aligned to ground truth."]

        # Without ground truth there is no second frame to conflict with.
        transform = np.eye(4)

    positions = transform_points(transform, estimated.positions)
    recording.log("trajectory/estimated", rr.LineStrips3D([positions], colors=[ORANGE]), static=True)

    # A single moving point ties the 3D view to the time cursor.
    recording.send_columns(
        "trajectory/estimated/camera",
        indexes=[_time_column(estimated.timestamps, _start_time(evaluation))],
        columns=rr.Points3D.columns(positions=positions),
    )
    recording.log("trajectory/estimated/camera", rr.Points3D.from_fields(colors=[ORANGE], radii=[0.04]), static=True)
    return []


def _log_maps(recording: rr.RecordingStream, evaluation: Evaluation, max_points: int) -> list[str]:
    """Log each cloud once, in the ground-truth frame."""
    run = evaluation.run
    transform = evaluation.t_gt_map
    notes = []

    if run.ground_truth is not None:
        _log_cloud(recording, "map/ground_truth", run.ground_truth, np.eye(4), GRAY, max_points)

    if transform is None:
        if run.ground_truth is not None or run.trajectory_gt is not None:
            if run.reconstruction is not None or run.gaussians is not None:
                notes.append("The reconstructed map is hidden because its frame could not be related to ground truth.")

            return notes

        transform = np.eye(4)

    if run.reconstruction is not None:
        # This includes the ICP correction, if one was applied before scoring.
        scored = evaluation.reconstruction.details.get("source") == "reconstruction"
        refined = evaluation.reconstruction.t_gt_reconstruction
        shown = refined if scored and refined is not None else transform
        _log_cloud(recording, "map/reconstruction", run.reconstruction, shown, BLUE, max_points)

    if run.gaussians is not None:
        _log_cloud(recording, "map/gaussians", run.gaussians, transform, ORANGE, max_points)

    return notes


def _log_cloud(
    recording: rr.RecordingStream,
    entity: str,
    cloud: o3d.geometry.PointCloud,
    transform: np.ndarray,
    color: list[int],
    max_points: int,
) -> None:
    """Log a cloud, thinned evenly if it exceeds the display limit."""
    points = np.asarray(cloud.points)

    if len(points) > max_points:
        points = points[np.linspace(0, len(points) - 1, max_points).astype(int)]

    recording.log(entity, rr.Points3D(transform_points(transform, points), colors=[color], radii=[0.008]), static=True)


def _log_series(recording: rr.RecordingStream, table: pd.DataFrame) -> None:
    """Send every measured per-frame quantity as one batch."""
    if table.empty:
        return

    start = float(table["timestamp"].iloc[0])

    for entity, name, label in SERIES:
        if name not in table or table[name].isna().all():
            continue

        # Unmeasured frames are left out, not drawn as zero.
        measured = table[table[name].notna()]
        recording.log(entity, rr.SeriesLines(names=[label]), static=True)
        recording.send_columns(
            entity,
            indexes=[_time_column(measured["timestamp"].to_numpy(), start)],
            columns=rr.Scalars.columns(scalars=measured[name].to_numpy()),
        )


def _start_time(evaluation: Evaluation) -> float:
    """Use the first metrics frame as time zero, so all panels share one clock."""
    if not evaluation.per_frame.empty:
        return float(evaluation.per_frame["timestamp"].iloc[0])

    return float(evaluation.run.trajectory_est.timestamps[0])


def _time_column(timestamps: np.ndarray, start: float) -> rr.TimeColumn:
    return rr.TimeColumn(TIMELINE, duration=timestamps - start)


def _markdown(evaluation: Evaluation, notes: list[str]) -> str:
    """Summarize metrics, gaps and warnings for the viewer."""
    metrics = evaluation.metrics
    lines = [f"# {evaluation.run.name}", f"Policy: **{evaluation.experiment.policy}**", ""]

    if evaluation.run.metadata.synthetic:
        lines += ["**Synthetic data. These numbers say nothing about a real policy.**", ""]

    lines += ["| Metric | Value |", "| --- | --- |"]
    lines += [f"| {name} | {value:.6g} |" for name, value in sorted(metrics.values.items())]
    lines += [f"| {name} | unavailable: {reason} |" for name, reason in sorted(metrics.unavailable.items())]

    if notes or metrics.warnings:
        lines += ["", "## Warnings", ""] + [f"- {text}" for text in notes + metrics.warnings]

    return "\n".join(lines)


def _blueprint() -> rrb.Blueprint:
    """Place the 3D scene next to the time series, one quantity per plot."""

    def series(name: str, *entities: str) -> rrb.TimeSeriesView:
        return rrb.TimeSeriesView(name=name, origin="/", contents=list(entities))

    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(
                    name="Scene (ground-truth frame)",
                    origin="/",
                    contents=["trajectory/ground_truth", "trajectory/estimated/**", "map/**"],
                ),
                rrb.TextDocumentView(name="Metrics", origin="summary"),
                row_shares=[3, 2],
            ),
            rrb.Tabs(
                rrb.Vertical(
                    series("Translation error", "trajectory/error/translation"),
                    series("Rotation error", "trajectory/error/rotation"),
                    series("Information retention", "information/**"),
                    name="Accuracy",
                ),
                rrb.Vertical(
                    series("Gaussian count", "memory/active_gaussians", "memory/archived_gaussians"),
                    series("GPU memory", "memory/gpu_usage"),
                    series("CPU archive", "memory/cpu_archive"),
                    name="Memory",
                ),
                rrb.Vertical(
                    series("Tracking latency", "performance/tracking_latency"),
                    series("Mapping latency", "performance/mapping_latency"),
                    series("Memory-manager latency", "performance/memory_manager_latency"),
                    name="Performance",
                ),
            ),
        ),
        collapse_panels=True,
    )
