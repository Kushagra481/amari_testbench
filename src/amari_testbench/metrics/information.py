"""Information retained by memory-management operations.

For joint information matrices ``A`` (before) and ``B`` (after) over the same
d-dimensional state, with r = d - gauge_dim observable directions:

* log-det change   ``logdet(B) - logdet(A)``                  [nats]
* information loss ``logdet(A) - logdet(B)``                  [nats]
* retention ratio  ``(det(B) / det(A)) ** (1 / r)``           [dimensionless]

The retention ratio is the geometric mean, over state directions, of the share
of information kept. Taking the r-th root makes it comparable across state
sizes. The tempting ``logdet(B) / logdet(A)`` is not used: it changes with the
units of the state and is meaningless when a log-determinant is near zero.

These quantities are meaningful only if A and B share their state vector,
gauge and linearization point. That is not checkable from the numbers, so the
exporter has to declare it. Contributions of individual Gaussians are never
summed here: they are correlated through the shared camera poses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..ingestion.metrics_loader import InformationMatrices
from ..ingestion.run_loader import InformationDeclaration
from .memory import column
from .result import MetricSet

RATIO_METRICS = ("information/retention_ratio_mean", "information/retention_ratio_min")
LOGDET_METRICS = (
    "information/logdet_change_mean_nats",
    "information/loss_mean_nats",
    "information/loss_max_nats",
)
ALL_METRICS = RATIO_METRICS + LOGDET_METRICS

SYMMETRY_TOLERANCE = 1e-6

# Eigenvalues below this fraction of the largest are treated as zero.
RANK_TOLERANCE = 1e-12


@dataclass
class InformationResult:
    """Information metrics and the per-operation values behind them."""

    metrics: MetricSet = field(default_factory=MetricSet)
    # Columns: timestamp, logdet_change_nats, retention_ratio.
    per_event: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["timestamp", "logdet_change_nats", "retention_ratio"], dtype=float
        )
    )


def evaluate_information(
    matrices: InformationMatrices | None,
    table: pd.DataFrame | None,
    declaration: InformationDeclaration,
) -> InformationResult:
    """Compute retention metrics from matrices, or else from exported log-determinants."""
    result = InformationResult()
    before, after = column(table, "info_logdet_before"), column(table, "info_logdet_after")
    has_scalars = before is not None and after is not None

    if matrices is None and not has_scalars:
        result.metrics.mark_unavailable(ALL_METRICS, "no information measurements were exported")
        return result

    undeclared = [
        name
        for name in ("same_state", "same_linearization_point", "same_gauge")
        if not getattr(declaration, name)
    ]

    if undeclared:
        result.metrics.mark_unavailable(
            ALL_METRICS,
            f"run.yaml does not declare information.{', information.'.join(undeclared)} as true, "
            "so before/after values may not be comparable",
        )
        return result

    if matrices is not None:
        # Full matrices allow gauge and rank checks, so they take precedence.
        try:
            changes, rank = logdet_changes(matrices.before, matrices.after, declaration.gauge_dim)
        except ValueError as error:
            result.metrics.mark_unavailable(ALL_METRICS, str(error))
            return result

        timestamps, dimensions = matrices.timestamps, np.full(len(changes), float(rank))
    else:
        measured = before.notna() & after.notna()

        if not measured.any():
            result.metrics.mark_unavailable(ALL_METRICS, "no frame has both log-determinants")
            return result

        changes = (after - before)[measured].to_numpy()
        timestamps = table.loc[measured, "timestamp"].to_numpy()
        dimensions = _scalar_dimensions(table[measured], declaration)

    result.per_event = pd.DataFrame(
        {
            "timestamp": timestamps,
            "logdet_change_nats": changes,
            # A rank-deficient "after" has change -inf, which gives exp(-inf) = 0.
            "retention_ratio": np.nan if dimensions is None else np.exp(changes / dimensions),
        }
    )
    _summarize(result.metrics, result.per_event)
    return result


def logdet_changes(before: np.ndarray, after: np.ndarray, gauge_dim: int) -> tuple[np.ndarray, int]:
    """Compute ``logdet(after) - logdet(before)`` on the observable subspace.

    A gauge-free information matrix is singular, so its plain determinant is
    zero. The ``gauge_dim`` weakest directions of ``before`` are projected out
    of both matrices. Using one shared basis keeps the determinants comparable;
    separate pseudo-determinants would measure different subspaces.

    Returns:
        One change per matrix pair (-inf if an observable direction was wiped
        out), and the number of observable directions.

    Raises:
        ValueError: If the matrices are not valid information matrices.
    """
    dimension = before.shape[1]
    rank = dimension - gauge_dim

    if rank < 1:
        raise ValueError(f"gauge_dim {gauge_dim} leaves no observable direction in a {dimension}-dim state")

    changes = np.empty(len(before))

    for index, (a, b) in enumerate(zip(before, after)):
        for name, matrix in (("before", a), ("after", b)):
            if np.abs(matrix - matrix.T).max() > SYMMETRY_TOLERANCE * np.abs(matrix).max():
                raise ValueError(f"'{name}' information matrix {index} is not symmetric")

        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (a + a.T))
        kept, basis = eigenvalues[gauge_dim:], eigenvectors[:, gauge_dim:]
        threshold = RANK_TOLERANCE * eigenvalues[-1]

        if kept[0] <= threshold:
            raise ValueError(
                f"'before' information matrix {index} is singular beyond the declared gauge_dim={gauge_dim}"
            )

        remaining = np.linalg.eigvalsh(basis.T @ (0.5 * (b + b.T)) @ basis)

        if remaining[0] < -SYMMETRY_TOLERANCE * eigenvalues[-1]:
            raise ValueError(f"'after' information matrix {index} is not positive semi-definite")

        if remaining[0] <= threshold:
            changes[index] = -np.inf
        else:
            changes[index] = np.log(remaining).sum() - np.log(kept).sum()

    return changes, rank


def _scalar_dimensions(table: pd.DataFrame, declaration: InformationDeclaration) -> np.ndarray | None:
    """Return the observable dimension per frame, or None if it is unknown."""
    exported = column(table, "info_state_dim")

    if exported is not None:
        dimensions = exported.to_numpy() - declaration.gauge_dim
    elif declaration.state_dim is not None:
        dimensions = np.full(len(table), float(declaration.state_dim - declaration.gauge_dim))
    else:
        return None

    # NaN or non-positive dimensions would yield a wrong ratio, not a missing one.
    return dimensions if np.all(dimensions > 0) else None


def _summarize(metrics: MetricSet, events: pd.DataFrame) -> None:
    changes, ratios = events["logdet_change_nats"], events["retention_ratio"]

    if ratios.isna().any():
        metrics.mark_unavailable(
            RATIO_METRICS, "requires a valid state dimension ('info_state_dim' or information.state_dim)"
        )
    else:
        metrics.set("information/retention_ratio_mean", ratios.mean())
        metrics.set("information/retention_ratio_min", ratios.min())

    if np.isinf(changes).any():
        metrics.mark_unavailable(
            LOGDET_METRICS,
            f"{np.isinf(changes).sum()} operation(s) removed all information in some state direction, "
            "so the loss is unbounded",
        )
        return

    # Losses are not summed: operations at different times refer to different
    # states, so a total would double count.
    metrics.set("information/logdet_change_mean_nats", changes.mean())
    metrics.set("information/loss_mean_nats", -changes.mean())
    metrics.set("information/loss_max_nats", -changes.min())

    if (changes > 1e-9).any():
        metrics.warnings.append(
            "information increased in some operations; pruning cannot add information, so check for "
            "double counting or a changed linearization point"
        )
