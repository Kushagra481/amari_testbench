"""Static Matplotlib figures.

Figures are built with the object-oriented API instead of pyplot, so no global
state is touched and no display is needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..comparison import Comparison
from ..evaluation import Evaluation
from ..geometry import transform_points

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
ORANGE = "#f47230"

# (column, axis label) for each stacked panel.
MEMORY_PANELS = (
    ("active_gaussians", "Active Gaussians"),
    ("archived_gaussians", "Archived Gaussians"),
    ("gpu_mem_mb", "GPU memory (MB)"),
    ("cpu_archive_mb", "CPU archive (MB)"),
)
PERFORMANCE_PANELS = (
    ("tracking_ms", "Tracking (ms)"),
    ("mapping_ms", "Mapping (ms)"),
    ("memory_ms", "Memory manager (ms)"),
)
ERROR_PANELS = (
    ("derived_translation_error_m", "Translation error (m)"),
    ("derived_rotation_error_deg", "Rotation error (deg)"),
    ("derived_retention_ratio", "Information retention"),
)

# (metric, panel title) for the headline comparison.
COMPARISON_PANELS = (
    ("tracking/ate_rmse_m", "ATE RMSE (m)\nlower is better"),
    ("reconstruction/chamfer_m", "Chamfer distance (m)\nlower is better"),
    ("memory/gpu_peak_mb", "Peak GPU memory (MB)\nlower is better"),
    ("memory/total_peak_mb", "Peak GPU + CPU archive (MB)\nlower is better"),
    ("runtime/fps", "Frames per second\nhigher is better"),
    ("information/retention_ratio_mean", "Information retention\nhigher is better"),
)


def save_run_plots(evaluation: Evaluation, directory: Path) -> list[Path]:
    """Write every figure for which the run has data."""
    directory.mkdir(parents=True, exist_ok=True)
    title = _title(evaluation.run.name, evaluation.run.metadata.synthetic)
    table = evaluation.per_frame

    figures = {
        "trajectory.png": _trajectory_figure(evaluation, title),
        "errors.png": _panel_figure(table, ERROR_PANELS, title),
        "memory.png": _panel_figure(table, MEMORY_PANELS, title, evaluation.experiment.memory_budget_mb),
        "performance.png": _panel_figure(table, PERFORMANCE_PANELS, title),
    }

    paths = []

    for name, figure in figures.items():
        if figure is not None:
            paths.append(directory / name)
            figure.savefig(paths[-1], dpi=150)

    return paths


def save_comparison_plot(comparison: Comparison, path: Path) -> Path | None:
    """Plot each run as a dot and each policy mean as a bar, per headline metric.

    Individual runs are drawn rather than error bars, since a standard deviation
    from two or three repetitions suggests more certainty than there is.
    """
    panels = [(name, label) for name, label in COMPARISON_PANELS if name in comparison.runs]

    if not panels:
        return None

    policies = [str(name) for name in comparison.runs["policy"].unique()]
    columns = min(3, len(panels))
    rows = int(np.ceil(len(panels) / columns))

    figure = Figure(figsize=(3.6 * columns + 1.2, (0.38 * len(policies) + 1.4) * rows), layout="constrained")
    axes = figure.subplots(rows, columns, squeeze=False, sharey=True).ravel()

    for axis, (metric, label) in zip(axes, panels):
        for position, policy in enumerate(policies):
            values = comparison.runs.loc[comparison.runs["policy"] == policy, metric].dropna()

            if values.empty:
                axis.annotate("n/a", (0.02, position), xycoords=("axes fraction", "data"), va="center", color=MUTED)
                continue

            axis.scatter(
                values, np.full(len(values), position), s=42, color=BLUE, edgecolors="white", linewidths=1, zorder=3
            )
            axis.vlines(values.mean(), position - 0.3, position + 0.3, color=INK, linewidth=2, zorder=2)

        axis.set_title(label, fontsize=9, color=INK, loc="left")
        axis.margins(x=0.12)
        _style(axis)

    # The y axis is shared, so labels and direction are set only once.
    axes[0].set_yticks(range(len(policies)), policies)
    axes[0].set_ylim(len(policies) - 0.4, -0.6)

    for axis in axes[len(panels) :]:
        axis.set_visible(False)

    figure.suptitle(
        _title("Policy comparison (dots: runs, bars: mean)", comparison.synthetic), fontsize=11, x=0.01, ha="left"
    )
    figure.savefig(path, dpi=150)
    return path


def _trajectory_figure(evaluation: Evaluation, title: str) -> Figure | None:
    """Plot the aligned estimate against ground truth in the plane of most motion."""
    estimated, ground_truth = evaluation.run.trajectory_est, evaluation.run.trajectory_gt
    transform = evaluation.trajectory.t_gt_est

    # Unaligned trajectories live in different frames, so drawing them together
    # would suggest an error that does not exist.
    if estimated is None or ground_truth is None or transform is None:
        return None

    aligned = transform_points(transform, estimated.positions)
    first, second = sorted(np.argsort(np.ptp(ground_truth.positions, axis=0))[-2:])

    figure = Figure(figsize=(6, 5.5), layout="constrained")
    axis = figure.subplots()
    axis.plot(
        ground_truth.positions[:, first], ground_truth.positions[:, second], color=INK, linewidth=2, label="Ground truth"
    )
    axis.plot(aligned[:, first], aligned[:, second], color=ORANGE, linewidth=1.5, label="Estimated, SE(3) aligned")

    axis.set_xlabel(f"{'xyz'[first]} (m)", color=MUTED)
    axis.set_ylabel(f"{'xyz'[second]} (m)", color=MUTED)
    axis.set_aspect("equal", adjustable="datalim")
    figure.legend(loc="outside lower center", frameon=False, fontsize=9, ncols=2)
    _style(axis)
    figure.suptitle(title, fontsize=11)
    return figure


def _panel_figure(
    table: pd.DataFrame, panels: tuple[tuple[str, str], ...], title: str, budget_mb: float | None = None
) -> Figure | None:
    """Stack one single-series panel per measured column on a shared time axis."""
    available = [(name, label) for name, label in panels if name in table and table[name].notna().any()]

    if not available:
        return None

    figure = Figure(figsize=(8, 1.9 * len(available) + 0.6), layout="constrained")
    axes = figure.subplots(len(available), 1, squeeze=False, sharex=True).ravel()
    elapsed = table["timestamp"] - table["timestamp"].iloc[0]

    for axis, (name, label) in zip(axes, available):
        measured = table[name].notna()
        axis.plot(elapsed[measured], table.loc[measured, name], color=BLUE, linewidth=1.5)
        axis.set_title(label, fontsize=9, color=INK, loc="left")
        _style(axis)

        if name == "gpu_mem_mb" and budget_mb is not None:
            axis.axhline(budget_mb, color=MUTED, linewidth=1, linestyle="--")
            axis.annotate(
                "budget", (1.0, budget_mb), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                textcoords="offset points", ha="right", fontsize=8, color=MUTED,
            )  # fmt: skip

    axes[-1].set_xlabel("Time since first frame (s)", color=MUTED)
    figure.suptitle(title, fontsize=11)
    return figure


def _style(axis: Axes) -> None:
    """Keep grid and frame in the background."""
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)

    for spine in axis.spines.values():
        spine.set_visible(False)


def _title(text: str, synthetic: bool) -> str:
    """Mark generated data in the figure itself, since figures get copied around."""
    return f"{text} [SYNTHETIC DATA]" if synthetic else text
