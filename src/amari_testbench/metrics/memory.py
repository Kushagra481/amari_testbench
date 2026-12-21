"""Memory-efficiency metrics.

All memory columns are in MB, where 1 MB = 1024^2 bytes. That matches
``torch.cuda.max_memory_allocated() / 1024**2``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .result import MetricSet

# (metric name, source column, statistic)
STATISTICS = (
    ("memory/active_gaussians_mean", "active_gaussians", "mean"),
    ("memory/active_gaussians_peak", "active_gaussians", "max"),
    ("memory/archived_gaussians_mean", "archived_gaussians", "mean"),
    ("memory/gpu_mean_mb", "gpu_mem_mb", "mean"),
    ("memory/gpu_peak_mb", "gpu_mem_mb", "max"),
    ("memory/cpu_archive_peak_mb", "cpu_archive_mb", "max"),
)

TOTAL_PEAK = "memory/total_peak_mb"
COMPRESSION_RATIO = "memory/archive_compression_ratio"
OVER_BUDGET = "memory/frames_over_budget_pct"

# (relative metric, absolute metric it is derived from)
REDUCTIONS = (
    ("memory/gpu_peak_reduction_pct", "memory/gpu_peak_mb"),
    ("memory/gpu_mean_reduction_pct", "memory/gpu_mean_mb"),
    ("memory/total_peak_reduction_pct", TOTAL_PEAK),
    ("memory/active_gaussians_peak_reduction_pct", "memory/active_gaussians_peak"),
)


def column(table: pd.DataFrame | None, name: str) -> pd.Series | None:
    """Return a column, or None if it is absent or was never measured."""
    if table is None or name not in table or table[name].isna().all():
        return None

    return table[name]


def evaluate_memory(table: pd.DataFrame | None, budget_mb: float | None = None) -> MetricSet:
    """Compute memory statistics over the frames in which each value was measured."""
    metrics = MetricSet()

    for name, source, statistic in STATISTICS:
        values = column(table, source)

        if values is None:
            metrics.mark_unavailable([name], f"'{source}' was not exported")
        else:
            metrics.set(name, getattr(values, statistic)())

    gpu, archive = column(table, "gpu_mem_mb"), column(table, "cpu_archive_mb")

    # Peaks may occur at different times, so add per frame before taking the
    # maximum. This total exposes policies that merely move memory to the CPU.
    if gpu is None or archive is None:
        metrics.mark_unavailable([TOTAL_PEAK], "requires both 'gpu_mem_mb' and 'cpu_archive_mb'")
    else:
        metrics.set(TOTAL_PEAK, (gpu + archive).max())

    if budget_mb is None:
        metrics.mark_unavailable([OVER_BUDGET], "no memory budget configured")
    elif gpu is None:
        metrics.mark_unavailable([OVER_BUDGET], "'gpu_mem_mb' was not exported")
    else:
        metrics.set(OVER_BUDGET, 100.0 * (gpu.dropna() > budget_mb).mean())

    _add_compression_ratio(metrics, archive, column(table, "cpu_archive_raw_mb"))
    return metrics


def compare_to_baseline(run: dict[str, float], baselines: list[dict[str, float]]) -> MetricSet:
    """Compute the memory saved relative to no-pruning runs of the same sequence.

    ``reduction_pct = 100 * (1 - run / baseline)``, where the baseline is the
    mean over its repetitions. Negative values mean more memory was used.
    """
    metrics = MetricSet()

    for name, source in REDUCTIONS:
        reference = [baseline[source] for baseline in baselines if source in baseline]

        if not baselines:
            metrics.mark_unavailable([name], "no no_pruning baseline was provided")
        elif source not in run or len(reference) != len(baselines):
            metrics.mark_unavailable([name], f"'{source}' is unavailable in the run or its baseline")
        elif np.mean(reference) <= 0:
            metrics.mark_unavailable([name], f"baseline '{source}' is zero")
        else:
            metrics.set(name, 100.0 * (1.0 - run[source] / np.mean(reference)))

    return metrics


def _add_compression_ratio(metrics: MetricSet, stored: pd.Series | None, raw: pd.Series | None) -> None:
    """Compute uncompressed / stored archive size at the last frame having both.

    The final state is used because the archive only becomes representative
    once it has filled; averaging ratios would overweight a nearly empty one.
    """
    if stored is None or raw is None:
        metrics.mark_unavailable(
            [COMPRESSION_RATIO], "requires both 'cpu_archive_mb' and 'cpu_archive_raw_mb'"
        )
        return

    usable = (stored > 0) & (raw > 0)

    if not usable.any():
        metrics.mark_unavailable([COMPRESSION_RATIO], "the archive was never used")
        return

    metrics.set(COMPRESSION_RATIO, raw[usable].iloc[-1] / stored[usable].iloc[-1])
