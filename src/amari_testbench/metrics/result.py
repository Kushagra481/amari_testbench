"""Container shared by every metric module."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class MetricSet:
    """Metric values plus an explicit reason for each one that is missing.

    A metric is in exactly one of ``values`` or ``unavailable``. Names have the
    form ``group/name_unit``, where the suffix states the unit: ``_m``,
    ``_deg``, ``_ms``, ``_s``, ``_mb`` (1024^2 bytes), ``_pct`` or ``_nats``.
    Names without a unit suffix are counts or dimensionless ratios.
    """

    values: dict[str, float] = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def set(self, name: str, value: float) -> None:
        """Store a finite value, or mark the metric unavailable if it is not."""
        if math.isfinite(value):
            self.values[name] = float(value)
            self.unavailable.pop(name, None)
        else:
            self.mark_unavailable([name], f"computation produced a non-finite value ({value})")

    def mark_unavailable(self, names: list[str] | tuple[str, ...], reason: str) -> None:
        """Record why metrics could not be computed."""
        for name in names:
            self.values.pop(name, None)
            self.unavailable[name] = reason

    def merge(self, other: MetricSet) -> None:
        """Add another module's metrics to this set."""
        self.values.update(other.values)
        self.unavailable.update(other.unavailable)
        self.warnings.extend(other.warnings)
