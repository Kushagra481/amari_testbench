"""Experiment definitions, run identity and the generated report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from amari.config import DatasetConfig, fingerprint, load_amari_config
from amari.experiments import BUDGETS, SUITES, baseline_of, variants
from amari.report import write_report
from amari.tracking import _flatten
from amari_testbench.errors import ConfigError, InputError

CONFIG = Path(__file__).resolve().parents[2] / "config" / "amari.yaml"


@pytest.mark.parametrize("suite", SUITES)
def test_every_variant_is_a_valid_and_distinct_configuration(suite):
    configurations = [load_amari_config(CONFIG, changes) for changes in variants(suite).values()]
    assert len({repr(configuration) for configuration in configurations}) == len(configurations)


def test_pruning_policies_share_one_budget():
    policies = [load_amari_config(CONFIG, c).backend.mapping for c in variants("mapping").values()]
    budgets = {mapping.max_gaussians for mapping in policies if mapping.policy != "no_pruning"}
    assert len(budgets) == 1 and None not in budgets


def test_budget_labels_state_the_storage():
    torch = pytest.importorskip("torch")
    from amari.backend.store import _bytes, _empty

    block = {key: torch.zeros((1, *value.shape[1:]), dtype=value.dtype) for key, value in _empty("cpu").items()}

    for label, budget in BUDGETS.items():
        assert label == f"{budget * _bytes(block) / 2**20:.1f}MB"


@pytest.mark.parametrize("suite", SUITES)
def test_baseline_runs_before_the_variants_compared_with_it(suite):
    labels = list(variants(suite))
    assert all(labels.index(baseline_of(suite, label)) <= labels.index(label) for label in labels)


def test_overrides_are_typed_and_checked():
    config = load_amari_config(CONFIG, ["dataset.max_frames=5", "backend.navigation.goal=[1, 2, 3]"])
    assert config.dataset.max_frames == 5 and config.backend.navigation.goal == [1, 2, 3]
    with pytest.raises(ConfigError, match="section.key=value"):
        load_amari_config(CONFIG, ["dataset.max_frames"])


def test_run_identity_depends_on_settings_and_code():
    base = fingerprint(DatasetConfig(), code=("cpp/*",))
    assert base == fingerprint(DatasetConfig(), code=("cpp/*",))
    assert base != fingerprint(DatasetConfig(stride=2), code=("cpp/*",))
    assert base != fingerprint(DatasetConfig(), code=("cpp/*", "src/amari/poses.py"))


def test_report_is_generated_from_tables_and_keeps_the_introduction(tmp_path):
    metrics = _flatten({"trajectory": {"ate_rmse_m": 0.0123}, "tracking": {"tracked_fraction": 1.0}})
    pd.DataFrame([{"variant": "clean/orb", **metrics}]).to_csv(tmp_path / "frontend.csv", index=False)
    output = tmp_path / "RESULTS.md"
    write_report(tmp_path, output)
    output.write_text(output.read_text(encoding="utf-8").replace("# Results", "# Results\n\nMy notes."), encoding="utf-8")
    text = write_report(tmp_path, output).read_text(encoding="utf-8")

    assert text.count("| clean/orb | 1.23 | n/a |") == 1
    assert "My notes." in text

    with pytest.raises(InputError, match="no suite results"):
        write_report(tmp_path / "missing", output)
