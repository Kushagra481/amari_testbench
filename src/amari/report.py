"""Generate docs/RESULTS.md from the tables of the experiment suites.

Every number comes from a stored evaluation; nothing is entered by hand.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amari_testbench.errors import InputError

# suite -> (heading, columns as (metric, title, factor, format))
LOCALIZATION = [
    ("trajectory/ate_rmse_m", "ATE [cm]", 100, "{:.2f}"),
    ("trajectory/rpe_translation_m", "RPE [cm/s]", 100, "{:.2f}"),
    ("trajectory/rpe_rotation_deg", "RPE [°/s]", 1, "{:.2f}"),
    ("reprojection/rmse_px", "Reprojection RMSE [px]", 1, "{:.2f}"),
    ("tracking/tracked_fraction", "Tracked [%]", 100, "{:.1f}"),
    ("tracking/losses", "Losses", 1, "{:.0f}"),
    ("tracking/recoveries", "Recoveries", 1, "{:.0f}"),
]
APPEARANCE = [
    ("rendering/psnr_db", "PSNR [dB]", 1, "{:.2f}"),
    ("rendering/ssim", "SSIM", 1, "{:.3f}"),
    ("rendering/lpips", "LPIPS", 1, "{:.3f}"),
]
# Always together: pixels without a map are not part of the error.
DEPTH = [("depth/rmse_m", "Depth RMSE [cm]", 100, "{:.1f}"), ("depth/coverage", "Depth coverage [%]", 100, "{:.1f}")]
MEMORY = [
    ("memory/map_final_mb", "Map [MB]", 1, "{:.2f}"),
    ("memory/compression_ratio", "Compression", 1, "{:.1f}x"),
    ("memory/map_update_median_ms", "Update, median [ms]", 1, "{:.0f}"),
    ("memory/map_update_p95_ms", "Update, p95 [ms]", 1, "{:.0f}"),
    ("memory/map_retrieval_median_ms", "Retrieval, median [ms]", 1, "{:.1f}"),
]
CHANGES = [
    ("degradation/ate_rmse_m_change", "ATE change [cm]", 100, "{:+.2f}"),
    ("degradation/rpe_translation_m_change", "RPE change [cm/s]", 100, "{:+.2f}"),
    ("degradation/psnr_db_change", "PSNR change [dB]", 1, "{:+.2f}"),
    ("degradation/ssim_change", "SSIM change", 1, "{:+.3f}"),
    ("degradation/lpips_change", "LPIPS change", 1, "{:+.3f}"),
    ("degradation/depth_rmse_m_change", "Depth RMSE change [cm]", 100, "{:+.1f}"),
]
TIMES = [
    ("performance/frontend_time_s", "Frontend [s]", 1, "{:.0f}"),
    ("performance/backend_time_s", "Backend [s]", 1, "{:.0f}"),
    ("performance/end_to_end_time_s", "End to end [s]", 1, "{:.0f}"),
    ("performance/end_to_end_offline_fps", "Offline throughput [frames/s]", 1, "{:.2f}"),
]

TABLES = {
    "frontend": (
        "Frontend: ORB, MoE, and both",
        [
            *LOCALIZATION,
            ("performance/frontend_time_s", "Frontend [s]", 1, "{:.0f}"),
            ("performance/frontend_offline_fps", "Offline throughput [frames/s]", 1, "{:.2f}"),
        ],
    ),
    "mapping": (
        "Mapping: storage and pruning",
        [
            *APPEARANCE, *DEPTH,
            ("geometry/f_score_5cm", "F-score 5 cm", 1, "{:.3f}"),
            *MEMORY, *TIMES,
        ],
    ),
    "budget": ("Memory budgets: what compression costs", [*MEMORY[:2], *APPEARANCE, *DEPTH, *CHANGES]),
    "robustness": ("Robustness: ORB+MoE in every condition", [*LOCALIZATION[:5], *APPEARANCE, *DEPTH]),
    "planning": (
        "Planning: static and incremental map",
        [
            ("planning/requests", "Plans", 1, "{:.0f}"),
            ("planning/success_fraction", "Found [%]", 100, "{:.0f}"),
            ("planning/replans_blocked", "Replans, blocked", 1, "{:.0f}"),
            ("planning/replans_off_path", "Replans, off path", 1, "{:.0f}"),
            ("planning/latency_mean_ms", "Latency [ms]", 1, "{:.0f}"),
            ("planning/latency_p95_ms", "Latency p95 [ms]", 1, "{:.0f}"),
            ("planning/path_length_mean_m", "Length [m]", 1, "{:.2f}"),
            ("planning/map_clearance_mean_m", "Clearance, own map [m]", 1, "{:.2f}"),
            ("planning/reference_clearance_mean_m", "Clearance, reference [m]", 1, "{:.2f}"),
            ("planning/reference_collision_fraction", "Path in collision [%]", 100, "{:.1f}"),
            ("planning/unknown_fraction", "Path in unknown space [%]", 100, "{:.1f}"),
        ],
    ),
}


def results_tables(reports: Path) -> str:
    """Return all available suite tables as Markdown."""
    parts = []

    for suite, (heading, columns) in TABLES.items():
        path = reports / f"{suite}.csv"

        if path.is_file():
            parts.append(f"## {heading}\n\n{_markdown(pd.read_csv(path), columns)}")

    if not parts:
        raise InputError(f"{reports}: no suite results; run python run_slam.py suite <name> first")

    return "\n\n".join(parts) + "\n"


def write_report(reports: Path, output: Path) -> Path:
    """Replace the generated part of the report and keep the text above it."""
    marker = "<!-- generated tables: python run_slam.py report -->\n"
    text = output.read_text(encoding="utf-8") if output.is_file() else "# Results\n\n" + marker
    introduction = text.split(marker)[0]
    output.write_text(f"{introduction}{marker}\n{results_tables(reports)}", encoding="utf-8", newline="\n")
    return output


def _markdown(table: pd.DataFrame, columns: list[tuple[str, str, float, str]]) -> str:
    lines = ["| Variant | " + " | ".join(title for _, title, _, _ in columns) + " |"]
    lines.append("|---|" + "---:|" * len(columns))

    for _, row in table.iterrows():
        cells = []

        for metric, _, factor, style in columns:
            value = row.get(metric)
            cells.append("n/a" if value is None or pd.isna(value) else style.format(factor * value))

        lines.append(f"| {row['variant']} | " + " | ".join(cells) + " |")

    return "\n".join(lines)
