"""Baseline experiments: define variants, run both passes, evaluate, track.

Each suite changes one thing relative to the base configuration:

    frontend   ORB only, MoE only, both; for every weather condition
    mapping    flat map, hierarchical storage, pruning policies at equal budget
    budget     two pruning policies at four budgets, against the unpruned map
    planning   static map against an incrementally updated one
    robustness both passes for every condition; all but "clean" are synthetic
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from .backend.pipeline import run_backend
from .config import CONDITIONS, FEATURE_MODES, AmariConfig, load_amari_config
from .evaluation import evaluate_backend, evaluate_frontend, is_current
from .frontend.pipeline import run_frontend
from .tracking import final_metrics, track

SUITES = ("frontend", "mapping", "budget", "planning", "robustness")

FLAT = "backend.mapping.storage=flat"
# Label -> largest number of Gaussians. One takes 80 bytes with its bookkeeping.
BUDGETS = {"0.8MB": 10_000, "1.5MB": 20_000, "3.1MB": 40_000, "6.1MB": 80_000}
UNLIMITED = ["backend.mapping.policy=no_pruning", "backend.mapping.max_gaussians=null"]


def variants(suite: str) -> dict[str, list[str]]:
    """Label -> configuration overrides."""
    if suite == "frontend":
        return {
            f"{condition}/{features}": [f"dataset.condition={condition}", f"frontend.features={features}"]
            for condition in CONDITIONS
            for features in FEATURE_MODES
        }
    if suite == "mapping":
        return {
            "baseline_flat": [FLAT, *UNLIMITED],
            "hierarchical": UNLIMITED,
            "hierarchical_fifo": ["backend.mapping.policy=fifo"],
            "hierarchical_opacity": ["backend.mapping.policy=opacity"],
            "hierarchical_information": ["backend.mapping.policy=information_aware"],
        }
    if suite == "budget":
        return {"unpruned": [FLAT, *UNLIMITED]} | {
            f"{policy}/{label}": [f"backend.mapping.policy={policy}", f"backend.mapping.max_gaussians={budget}"]
            for policy in ("opacity", "information_aware")
            for label, budget in BUDGETS.items()
        }
    if suite == "robustness":
        return {condition: [f"dataset.condition={condition}"] for condition in CONDITIONS}
    if suite == "planning":
        return {f"{mode}_map": [f"backend.navigation.map_mode={mode}"] for mode in ("static", "incremental")}

    raise ValueError(f"unknown suite {suite!r}")


def baseline_of(suite: str, label: str) -> str:
    """The variant that another one is compared with: always the first, per condition in the frontend suite."""
    return f"{label.split('/')[0]}/orb" if suite == "frontend" else next(iter(variants(suite)))


def run_suite(config_path: Path, suite: str, overrides: list[str], force: bool = False) -> pd.DataFrame:
    """Run all variants of a suite one after the other and write a table.

    Runs are never parallel: they would compete for the GPU and falsify each
    other's timings.
    """
    rows: list[dict] = []
    finished: dict[str, dict[str, float]] = {}

    for label, changes in variants(suite).items():
        print(f"\n=== {suite}: {label}", flush=True)
        # Variant settings come last, so that user overrides cannot undo them.
        config = load_amari_config(config_path, [*overrides, *changes])
        name = baseline_of(suite, label)
        # The baseline itself comes first and is compared with nothing.
        baseline = (name, finished[name]) if name in finished else None
        finished[label] = run_variant(config, suite, label, force, baseline)
        rows.append({"variant": label, **finished[label]})

    table = pd.DataFrame(rows)
    output = Path(config.runs_dir).expanduser() / "reports"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / f"{suite}.csv", index=False)
    return table


def run_variant(
    config: AmariConfig, suite: str, label: str, force: bool = False,
    baseline: tuple[str, dict[str, float]] | None = None,
) -> dict[str, float]:  # fmt: skip
    """Run one configuration as far as the suite needs it, and return flat metrics."""
    frontend = run_frontend(config, force and suite == "frontend")
    _evaluated(frontend, lambda: evaluate_frontend(frontend))
    backend = None

    if suite != "frontend":
        # Without the label, so that suites share runs with equal settings.
        backend = run_backend(config, frontend, force=force)
        _evaluated(backend, lambda: evaluate_backend(backend, frontend))

    track(config, f"amari_{suite}", label, frontend, backend, baseline)
    return final_metrics(frontend, backend)


def _evaluated(directory: Path, evaluate: Callable[[], object]) -> None:
    """Reuse a stored evaluation. It is deleted with its run whenever that is redone."""
    if not is_current(directory):
        evaluate()
