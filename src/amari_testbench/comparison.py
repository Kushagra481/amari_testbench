"""Compare evaluated runs across memory-management policies."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .config import BASELINE_POLICY, POLICIES
from .errors import ComparisonError
from .evaluation import SCHEMA_VERSION
from .metrics.memory import compare_to_baseline


@dataclass
class Comparison:
    """Per-run values and per-policy statistics.

    ``runs`` has one row per run and one column per metric. ``policies`` is in
    long form with the columns metric, policy, n, mean, std, min and max.
    """

    runs: pd.DataFrame
    policies: pd.DataFrame
    synthetic: bool
    warnings: list[str] = field(default_factory=list)


def load_summary(result_dir: Path) -> dict[str, Any]:
    """Read summary.json from a result directory."""
    path = result_dir / "summary.json"

    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"{path}: cannot read evaluation summary: {error}") from error

    if summary.get("schema_version") != SCHEMA_VERSION:
        raise ComparisonError(f"{path}: unsupported summary schema; evaluate the run again")

    return summary


def check_comparable(descriptors: dict[str, dict[str, Any]]) -> None:
    """Raise unless all runs share sequence, ground truth, length and settings.

    Args:
        descriptors: Run name -> output of ``evaluation.comparability``.
    """
    names = list(descriptors)
    reference = descriptors[names[0]]

    for name in names[1:]:
        for key, expected in reference.items():
            actual = descriptors[name][key]

            if actual != expected:
                raise ComparisonError(
                    f"runs '{names[0]}' and '{name}' are not comparable: "
                    f"{key} differs ({expected!r} vs {actual!r})"
                )


def compare(summaries: list[dict[str, Any]]) -> Comparison:
    """Aggregate evaluated runs by policy.

    Memory reductions are recomputed here from the no-pruning runs present, so
    they always refer to the baselines that are part of this comparison.
    """
    if len(summaries) < 2:
        raise ComparisonError("a comparison needs at least two runs")

    names = [summary["run_name"] for summary in summaries]

    if len(set(names)) != len(names):
        raise ComparisonError(f"run names must be unique, got {sorted(names)}")

    check_comparable({summary["run_name"]: summary["comparability"] for summary in summaries})

    baselines = [item["metrics"] for item in summaries if item["experiment"]["policy"] == BASELINE_POLICY]
    rows = []

    for summary in summaries:
        reductions = compare_to_baseline(summary["metrics"], baselines).values
        rows.append(
            {
                "run": summary["run_name"],
                "policy": summary["experiment"]["policy"],
                "memory_budget_mb": summary["experiment"]["memory_budget_mb"],
                **{**_without_reductions(summary["metrics"]), **reductions},
            }
        )

    runs = pd.DataFrame(rows)

    # Order rows by policy, following the canonical order rather than alphabet.
    runs["policy"] = pd.Categorical(runs["policy"], categories=POLICIES, ordered=True)
    runs = runs.sort_values(["policy", "run"], ignore_index=True)

    return Comparison(
        runs=runs,
        policies=_aggregate(runs),
        synthetic=any(summary["synthetic"] for summary in summaries),
        warnings=_fairness_warnings(summaries, has_baseline=bool(baselines)),
    )


def _without_reductions(metrics: dict[str, float]) -> dict[str, float]:
    """Drop reductions computed against some other set of baselines."""
    return {name: value for name, value in metrics.items() if not name.endswith("_reduction_pct")}


def _aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """Compute statistics per policy. ``n`` counts the runs that have the metric."""
    metrics = [name for name in runs if "/" in name]
    long = runs.melt(id_vars="policy", value_vars=metrics, var_name="metric")
    grouped = long.groupby(["metric", "policy"], observed=True)["value"]

    # std is the sample standard deviation, which is NaN for a single run:
    # one run says nothing about variability.
    statistics = grouped.agg(n="count", mean="mean", std="std", min="min", max="max")
    return statistics.reset_index()


def _fairness_warnings(summaries: list[dict[str, Any]], has_baseline: bool) -> list[str]:
    """List differences that do not forbid a comparison but do limit it."""
    warnings = []

    if not has_baseline:
        warnings.append("no no_pruning run present; memory reductions are unavailable")

    # The baseline is unbounded by definition, so only managed policies count.
    managed = [item for item in summaries if item["experiment"]["policy"] != BASELINE_POLICY]
    budgets = {item["experiment"]["memory_budget_mb"] for item in managed}

    if len(budgets) > 1:
        warnings.append(f"policies used different memory budgets: {sorted(budgets, key=str)}")

    sources = {item["reconstruction"].get("source") for item in summaries}

    if len(sources) > 1:
        warnings.append(f"reconstruction was scored on different kinds of cloud: {sorted(sources, key=str)}")

    counts = pd.Series([item["experiment"]["policy"] for item in summaries]).value_counts()
    single = sorted(counts[counts == 1].index)

    if single:
        warnings.append(f"only one run for {single}; variability cannot be assessed")

    if len({item["synthetic"] for item in summaries}) > 1:
        warnings.append("synthetic and real runs are mixed")

    return warnings
