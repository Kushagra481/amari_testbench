"""Export a backend run in the input format of the evaluation testbench.

    python run_evaluation.py --input <exported directory>

The testbench aligns rigidly, because it was written for RGB-D systems. A
monocular map has an arbitrary scale, so the export multiplies the estimate by
the scale factor of the offline alignment and says so in ``run.yaml``. Results
are comparable between Amari runs, not with systems that measure metric scale.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from amari_testbench.errors import InputError
from amari_testbench.geometry import matrices_to_quaternions

from .config import DatasetConfig
from .dataset import TumSequence
from .evaluation import reference_cloud
from .records import RecordReader


def export_run(frontend: Path, backend: Path, output: Path) -> Path:
    """Write one evaluated backend run to ``output``."""
    import open3d as o3d

    evaluation_path = backend / "evaluation.json"

    if not evaluation_path.is_file():
        raise InputError(f"{backend}: evaluate the run before exporting it")

    records = RecordReader(frontend)
    manifest = json.loads((backend / "manifest.json").read_text(encoding="utf-8"))
    trajectory = json.loads(evaluation_path.read_text(encoding="utf-8"))["trajectory_after_revision"]
    timeline = pd.read_csv(backend / "timeline.csv")
    sequence = TumSequence(DatasetConfig(**records.manifest["config"]["dataset"]))
    scale = trajectory["scale_factor"]
    output.mkdir(parents=True, exist_ok=True)

    # Only the part of the reference that overlaps the processed frames.
    reference = sequence.reference_trajectory()
    start, end = sequence.timestamps[[0, -1]]
    reference = reference[(reference[:, 0] >= start - 0.05) & (reference[:, 0] <= end + 0.05)]
    _write_trajectory(output / "trajectory_gt.csv", reference)

    with np.load(backend / "poses.npz") as data:
        poses = data["final"]

    quaternions = matrices_to_quaternions(poses[:, :3, :3])
    _write_trajectory(
        output / "trajectory_est.csv",
        np.column_stack([timeline["timestamp"], scale * poses[:, :3, 3], quaternions]),
    )

    pd.DataFrame(
        {
            "frame": timeline["frame_id"],
            "timestamp": timeline["timestamp"],
            "tracking_ms": timeline["frontend_ms"],
            "mapping_ms": timeline["mapping_ms"],
            "active_gaussians": timeline["active_gaussians"],
            "archived_gaussians": timeline["archived_gaussians"],
            "gpu_mem_mb": timeline["gpu_allocated_mb"],
            "cpu_archive_mb": timeline["map_cpu_mb"],
        }
    ).to_csv(output / "metrics.csv", index=False)

    with np.load(backend / "final_gaussians.npz") as data:
        centers = scale * data["means"][data["logit_opacity"] > 0]

    clouds = {"reconstruction": centers, "ground_truth": reference_cloud(sequence, backend.parents[2] / "reference")}

    for name, points in clouds.items():
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
        o3d.io.write_point_cloud(str(output / f"{name}.ply"), cloud)

    description = {
        "synthetic": False,
        "seed": manifest["config"]["seed"],
        "wall_time_s": manifest["wall_time_s"],
        "reconstruction_frame": "estimated_world",
        "experiment": {
            "dataset": "TUM RGB-D",
            "sequence": f"{manifest['sequence']} ({manifest['condition']})",
            "policy": manifest["config"]["mapping"]["policy"],
            "slam": {
                "input": "monocular RGB",
                "scale_correction": round(scale, 6),
                "features": records.manifest["config"]["frontend"]["features"],
                "storage": manifest["config"]["mapping"]["storage"],
                "max_gaussians": manifest["config"]["mapping"]["max_gaussians"],
            },
        },
    }
    (output / "run.yaml").write_text(yaml.safe_dump(description, sort_keys=False), encoding="utf-8")
    return output


def _write_trajectory(path: Path, rows: np.ndarray) -> None:
    np.savetxt(path, rows, delimiter=",", fmt="%.9f", header="timestamp,tx,ty,tz,qx,qy,qz,qw", comments="")
