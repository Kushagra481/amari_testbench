"""Information retention against closed-form results."""

import numpy as np
import pandas as pd
import pytest

from amari_testbench.ingestion.metrics_loader import InformationMatrices
from amari_testbench.ingestion.run_loader import InformationDeclaration
from amari_testbench.metrics.information import ALL_METRICS, LOGDET_METRICS, evaluate_information, logdet_changes

DECLARED = InformationDeclaration(state_dim=4, same_state=True, same_linearization_point=True, same_gauge=True)


def spd(rng: np.random.Generator, size: int = 4) -> np.ndarray:
    factor = rng.normal(size=(size, size + 3))
    return factor @ factor.T


def matrices(before: np.ndarray, after: np.ndarray) -> InformationMatrices:
    return InformationMatrices(np.array([0.0]), before[None], after[None])


def test_uniform_scaling_has_known_retention(rng):
    before = spd(rng)
    values = evaluate_information(matrices(before, 0.5 * before), None, DECLARED).metrics.values

    # det(0.5 A) = 0.5^4 det(A), and its fourth root brings back exactly 0.5.
    assert values["information/retention_ratio_mean"] == pytest.approx(0.5)
    assert values["information/logdet_change_mean_nats"] == pytest.approx(4 * np.log(0.5))
    assert values["information/loss_mean_nats"] == pytest.approx(-4 * np.log(0.5))


def test_retention_does_not_depend_on_state_units(rng):
    before, after = spd(rng), None
    after = before - 0.1 * np.outer(before[0], before[0]) / before[0, 0]
    units = np.diag([1000.0, 1.0, 0.01, 57.3])

    plain = evaluate_information(matrices(before, after), None, DECLARED).metrics.values
    scaled = evaluate_information(
        matrices(units @ before @ units, units @ after @ units), None, DECLARED
    ).metrics.values

    name = "information/retention_ratio_mean"
    assert plain[name] == pytest.approx(scaled[name])


def test_gauge_directions_are_projected_out(rng):
    # Embed a 4-dim problem in 6 dimensions with two unobservable directions.
    basis = np.linalg.qr(rng.normal(size=(6, 6)))[0][:, :4]
    before = basis @ spd(rng) @ basis.T
    changes, rank = logdet_changes(before[None], 0.25 * before[None], gauge_dim=2)

    assert rank == 4
    assert changes[0] == pytest.approx(4 * np.log(0.25))


def test_undeclared_gauge_freedom_is_rejected():
    result = evaluate_information(matrices(np.diag([1.0, 1, 1, 0]), np.eye(4)), None, DECLARED)
    assert "singular" in result.metrics.unavailable["information/retention_ratio_mean"]


def test_total_loss_in_one_direction_is_zero_retention_not_a_finite_loss():
    metrics = evaluate_information(matrices(np.eye(4), np.diag([1.0, 1, 1, 0])), None, DECLARED).metrics

    assert metrics.values["information/retention_ratio_min"] == 0.0
    assert set(LOGDET_METRICS) <= set(metrics.unavailable)


@pytest.mark.parametrize(
    "after", [np.diag([1.0, 1, 1, -1]), np.eye(4) + np.eye(4, k=1)], ids=["indefinite", "asymmetric"]
)
def test_invalid_matrices_are_rejected(after):
    assert evaluate_information(matrices(np.eye(4), after), None, DECLARED).metrics.values == {}


def test_scalar_logdets_agree_with_matrices(rng):
    before = spd(rng)
    after = 0.7 * before
    table = pd.DataFrame(
        {
            "timestamp": [0.0, 1.0],
            "info_logdet_before": [np.linalg.slogdet(before)[1], np.nan],
            "info_logdet_after": [np.linalg.slogdet(after)[1], np.nan],
        }
    )
    values = evaluate_information(None, table, DECLARED).metrics.values
    assert values["information/retention_ratio_mean"] == pytest.approx(0.7)


def test_unknown_state_dimension_leaves_only_logdet_metrics():
    table = pd.DataFrame({"timestamp": [0.0], "info_logdet_before": [2.0], "info_logdet_after": [1.5]})
    declaration = InformationDeclaration(same_state=True, same_linearization_point=True, same_gauge=True)
    metrics = evaluate_information(None, table, declaration).metrics

    assert metrics.values["information/loss_mean_nats"] == pytest.approx(0.5)
    assert "information/retention_ratio_mean" in metrics.unavailable


def test_nothing_is_computed_without_a_consistency_declaration():
    metrics = evaluate_information(matrices(np.eye(4), np.eye(4)), None, InformationDeclaration()).metrics

    assert metrics.values == {}
    assert "same_linearization_point" in metrics.unavailable["information/loss_mean_nats"]


def test_missing_information_is_unavailable():
    metrics = evaluate_information(None, None, DECLARED).metrics
    assert set(metrics.unavailable) == set(ALL_METRICS)


def test_information_gain_triggers_a_warning():
    metrics = evaluate_information(matrices(np.eye(4), 2 * np.eye(4)), None, DECLARED).metrics
    assert any("cannot add information" in text for text in metrics.warnings)
