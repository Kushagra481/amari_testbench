"""Runtime metrics. Latencies are in milliseconds, durations in seconds."""

from __future__ import annotations

import pandas as pd

from .memory import column
from .result import MetricSet

STAGE_COLUMNS = ("tracking_ms", "mapping_ms", "memory_ms")

STATISTICS = (
    ("runtime/tracking_mean_ms", "tracking_ms", "mean"),
    ("runtime/mapping_mean_ms", "mapping_ms", "mean"),
    ("runtime/memory_manager_mean_ms", "memory_ms", "mean"),
)

TRACKING_P95 = "runtime/tracking_p95_ms"
STAGE_SUM = "runtime/stage_time_sum_s"
WALL_METRICS = ("runtime/total_execution_s", "runtime/fps")


def evaluate_performance(table: pd.DataFrame | None, wall_time_s: float | None = None) -> MetricSet:
    """Compute latency statistics and throughput.

    Means cover only frames in which a stage ran: an empty ``mapping_ms`` cell
    on a non-keyframe is not a 0 ms mapping step.

    Execution time and FPS need a measured wall-clock time. The sum of stage
    latencies is reported separately and never stands in for it, because SLAM
    systems commonly run tracking and mapping in parallel.
    """
    metrics = MetricSet()

    for name, source, statistic in STATISTICS:
        values = column(table, source)

        if values is None:
            metrics.mark_unavailable([name], f"'{source}' was not exported")
        else:
            metrics.set(name, getattr(values, statistic)())

    tracking = column(table, "tracking_ms")

    if tracking is None:
        metrics.mark_unavailable([TRACKING_P95], "'tracking_ms' was not exported")
    else:
        metrics.set(TRACKING_P95, tracking.quantile(0.95))

    stages = [column(table, name) for name in STAGE_COLUMNS]

    # A partial sum would make a run with fewer exported stages look faster.
    if any(stage is None for stage in stages):
        metrics.mark_unavailable([STAGE_SUM], f"requires all of {', '.join(STAGE_COLUMNS)}")
    else:
        metrics.set(STAGE_SUM, sum(stage.sum() for stage in stages) / 1000.0)

    if wall_time_s is None:
        metrics.mark_unavailable(WALL_METRICS, "'wall_time_s' was not provided in run.yaml")
        return metrics

    metrics.set("runtime/total_execution_s", wall_time_s)

    if table is None:
        metrics.mark_unavailable(["runtime/fps"], "frame count unknown without per-frame metrics")
    else:
        metrics.set("runtime/fps", len(table) / wall_time_s)

    return metrics
