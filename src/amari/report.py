"""Generate docs/RESULTS.md from the tables of the experiment suites.

Every number comes from a stored evaluation; nothing is entered by hand.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amari_testbench.errors import InputError

# suite -> (heading, columns as (metric, title, factor, format))
TABLES = {
    "frontend": (
        "Frontend: ORB, MoE, and both",
        [
            ("trajectory/ate_rmse_m", "ATE [cm]", 100, "{:.2f}"),
            ("trajectory/rpe_translation_m", "RPE [cm/s]", 100, "{:.2f}"),
            ("trajectory/rpe_rotation_deg", "RPE [°/s]", 1, "{:.2f}"),
            ("trajectory/scale_factor", "Scale factor", 1, "{:.3f}"),
            ("tracking/tracked_fraction", "Tracked [%]", 100, "{:.1f}"),
            ("tracking/mean_orb_pose_inliers", "ORB inliers", 1, "{:.0f}"),
            ("tracking/mean_moe_pose_inliers", "MoE inliers", 1, "{:.0f}"),
            ("runtime/mean_orb_ms", "ORB [ms]", 1, "{:.0f}"),
            ("runtime/mean_moe_ms", "MoE [ms]", 1, "{:.0f}"),
            ("runtime/mean_tracking_ms", "Tracking [ms]", 1, "{:.0f}"),
        ],
    ),
    "mapping": (
        "Mapping: storage and pruning",
        [
            ("rendering/psnr_db", "PSNR [dB]", 1, "{:.2f}"),
            ("rendering/lpips", "LPIPS", 1, "{:.3f}"),
            ("rendering/dssim", "DSSIM", 1, "{:.4f}"),
            ("rendering/psnr_db_online", "PSNR online [dB]", 1, "{:.2f}"),
            ("geometry/accuracy_median_m", "Accuracy [cm]", 100, "{:.1f}"),
            ("geometry/completeness_median_m", "Completeness [cm]", 100, "{:.1f}"),
            ("geometry/f_score_5cm", "F-score 5 cm", 1, "{:.3f}"),
            ("memory/final_gaussians", "Gaussians", 1, "{:.0f}"),
            ("memory/mean_map_gpu_mb", "Map on GPU, mean [MB]", 1, "{:.2f}"),
            ("memory/peak_map_cpu_mb", "Map on CPU, peak [MB]", 1, "{:.2f}"),
            ("memory/peak_gpu_mb", "GPU peak [MB]", 1, "{:.0f}"),
            ("memory/peak_process_rss_mb", "Process RAM [MB]", 1, "{:.0f}"),
            ("runtime/mean_mapping_ms", "Mapping [ms/keyframe]", 1, "{:.0f}"),
            ("runtime/mean_render_ms", "Render [ms]", 1, "{:.1f}"),
        ],
    ),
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
