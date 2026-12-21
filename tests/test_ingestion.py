"""Loading of valid, malformed and incomplete input."""

import numpy as np
import pytest

from amari_testbench.config import EvaluationConfig, ExperimentConfig, load_config
from amari_testbench.errors import ConfigError, InputError
from amari_testbench.ingestion.metrics_loader import load_frame_metrics, load_information_matrices
from amari_testbench.ingestion.pointcloud_loader import load_point_cloud, make_point_cloud
from amari_testbench.ingestion.run_loader import RunMetadata, load_run, resolve_experiment
from amari_testbench.ingestion.trajectory_loader import load_trajectory

HEADER = "timestamp,tx,ty,tz,qx,qy,qz,qw\n"


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# --- Trajectories -----------------------------------------------------------


def test_csv_tum_and_numpy_trajectories_agree(tmp_path):
    rows = np.array([[0.0, 1, 2, 3, 0, 0, 0, 1], [0.1, 2, 3, 4, 0, 0, 1, 0]])
    np.savetxt(tmp_path / "a.csv", rows, delimiter=",", header=HEADER.strip(), comments="")
    np.savetxt(tmp_path / "a.txt", rows, header="timestamp tx ty tz qx qy qz qw")
    np.save(tmp_path / "a.npy", rows)

    for name in ("a.csv", "a.txt", "a.npy"):
        trajectory = load_trajectory(tmp_path / name)
        np.testing.assert_allclose(trajectory.positions, rows[:, 1:4])
        np.testing.assert_allclose(trajectory.rotations[1], np.diag([-1, -1, 1]), atol=1e-12)


def test_position_only_trajectory_has_no_rotations(tmp_path):
    path = write(tmp_path / "a.csv", "timestamp,tx,ty,tz\n0,0,0,0\n1,1,0,0\n")
    assert load_trajectory(path).rotations is None


def test_lost_poses_are_dropped_with_a_warning(tmp_path):
    path = write(tmp_path / "a.csv", HEADER + "0,0,0,0,0,0,0,1\n1,nan,0,0,0,0,0,1\n2,1,0,0,0,0,0,1\n")
    trajectory = load_trajectory(path)

    assert trajectory.timestamps.tolist() == [0, 2]
    assert "dropped 1 pose" in trajectory.warnings[0]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("timestamp,tx,ty\n0,0,0\n", "missing column"),
        ("timestamp,tx,ty,tz,qx\n0,0,0,0,0\n", "incomplete quaternion"),
        (HEADER, "empty"),
        (HEADER + "0,0,0,0,0,0,0,0\n", "norm"),
        (HEADER + "0,a,0,0,0,0,0,1\n", "cannot parse"),
        (HEADER + "0,0,0,0,0,0,0,1\n0,9,0,0,0,0,0,1\n", "share the same timestamp"),
    ],
)
def test_malformed_trajectories_raise_clear_errors(tmp_path, content, message):
    with pytest.raises(InputError, match=message):
        load_trajectory(write(tmp_path / "a.csv", content))


# --- Per-frame metrics ------------------------------------------------------


def test_empty_cells_stay_missing(tmp_path):
    table, _ = load_frame_metrics(write(tmp_path / "m.csv", "frame,timestamp,mapping_ms\n0,0,5\n1,1,\n"))
    assert table["mapping_ms"].isna().tolist() == [False, True]


def test_misspelled_columns_are_reported(tmp_path):
    table, warnings = load_frame_metrics(write(tmp_path / "m.csv", "frame,timestamp,gpu_memory\n0,0,5\n"))
    assert "gpu_memory" not in table
    assert "gpu_memory" in warnings[0]


def test_npz_metrics(tmp_path):
    np.savez(tmp_path / "m.npz", frame=[0, 1], timestamp=[0.0, 0.1], gpu_mem_mb=[1.0, 2.0])
    table, _ = load_frame_metrics(tmp_path / "m.npz")
    assert table["gpu_mem_mb"].tolist() == [1, 2]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("timestamp,tracking_ms\n0,1\n", "missing required"),
        ("frame,timestamp\n", "no frames"),
        ("frame,timestamp,gpu_mem_mb\n0,0,-1\n", "negative 'gpu_mem_mb'"),
        ("frame,timestamp,gpu_mem_mb\n0,0,abc\n", "not numeric"),
        ("frame,timestamp,gpu_mem_mb\n0,0,inf\n", "infinite"),
        ("frame,timestamp\n0,1\n0,2\n", "strictly increasing"),
    ],
)
def test_malformed_metrics_raise_clear_errors(tmp_path, content, message):
    with pytest.raises(InputError, match=message):
        load_frame_metrics(write(tmp_path / "m.csv", content))


def test_information_matrices_of_different_size_are_rejected(tmp_path):
    np.savez(tmp_path / "i.npz", timestamps=[0.0], before=np.eye(6)[None], after=np.eye(5)[None])

    with pytest.raises(InputError, match="same|both have shape"):
        load_information_matrices(tmp_path / "i.npz")


# --- Point clouds -----------------------------------------------------------


def test_gaussian_splatting_ply_loads_centres_only(tmp_path):
    properties = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "opacity", "scale_0", "rot_0"]
    header = ["ply", "format ascii 1.0", "element vertex 2", *(f"property float {p}" for p in properties), "end_header"]
    path = write(tmp_path / "g.ply", "\n".join([*header, "1 2 3 0 0 0 9 9 9 9", "4 5 6 0 0 0 9 9 9 9"]) + "\n")
    cloud, warnings = load_point_cloud(path)

    np.testing.assert_allclose(np.asarray(cloud.points), [[1, 2, 3], [4, 5, 6]])
    # The all-zero placeholder normals must not be used for point-to-plane.
    assert not cloud.has_normals()
    assert "normals" in warnings[0]


def test_non_finite_points_are_dropped_together_with_their_normals(tmp_path):
    np.save(tmp_path / "c.npy", [[np.nan, 0, 0, 1, 0, 0], [1, 1, 1, 0, 1, 0]])
    cloud, warnings = load_point_cloud(tmp_path / "c.npy")

    np.testing.assert_allclose(np.asarray(cloud.points), [[1, 1, 1]])
    np.testing.assert_allclose(np.asarray(cloud.normals), [[0, 1, 0]])
    assert "dropped 1" in warnings[0]


def test_unreadable_ply_raises(tmp_path):
    with pytest.raises(InputError, match="empty or unreadable"):
        load_point_cloud(write(tmp_path / "c.ply", "this is not a ply file"))


# --- Run directories and configuration --------------------------------------


def test_ambiguous_and_empty_run_directories_are_rejected(tmp_path):
    with pytest.raises(InputError, match="no recognised input"):
        load_run(tmp_path)

    write(tmp_path / "metrics.csv", "frame,timestamp\n0,0\n")
    np.savez(tmp_path / "metrics.npz", frame=[0], timestamp=[0.0])

    with pytest.raises(InputError, match="ambiguous"):
        load_run(tmp_path)


def test_unknown_run_yaml_keys_are_rejected(tmp_path):
    write(tmp_path / "metrics.csv", "frame,timestamp\n0,0\n")
    write(tmp_path / "run.yaml", "wall_time: 12\n")

    with pytest.raises(ConfigError, match="wall_time"):
        load_run(tmp_path)


def test_metadata_precedence():
    defaults = ExperimentConfig(dataset="config", sequence="config", policy="fifo")
    metadata = RunMetadata(experiment={"dataset": "run", "sequence": "run"})
    resolved = resolve_experiment(defaults, metadata, {"dataset": "cli", "sequence": None})

    assert (resolved.dataset, resolved.sequence, resolved.policy) == ("cli", "run", "fifo")


@pytest.mark.parametrize(
    "content",
    ["evaluation: {trajectory: {rpe_delta: 1}}", "experiment: {policy: random}", "evalution: {}", "- a list"],
)
def test_invalid_configuration_is_rejected(tmp_path, content):
    with pytest.raises(ConfigError):
        load_config(write(tmp_path / "config.yaml", content))


def test_fingerprint_changes_with_scoring_settings():
    changed = EvaluationConfig()
    changed.reconstruction.voxel_size_m = 0.02
    assert EvaluationConfig().fingerprint() == EvaluationConfig().fingerprint() != changed.fingerprint()


def test_make_point_cloud_keeps_normals():
    assert make_point_cloud(np.zeros((1, 3)), np.array([[0, 0, 1.0]])).has_normals()
