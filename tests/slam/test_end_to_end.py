"""Both passes on a small rendered sequence in the TUM layout."""

from __future__ import annotations

import json
import shutil

import cv2
import numpy as np
import pytest

from amari import dataset
from amari.config import AmariConfig, config_from_dict
from amari.dataset import TumSequence
from amari.poses import invert
from amari.records import RecordReader
from amari_testbench.errors import InputError
from amari_testbench.geometry import matrices_to_quaternions

from .conftest import make_pose
from .test_frontend import texture  # noqa: F401  Fixture shared between both files.

FRAMES = 40
FX, FY, CX, CY, _ = dataset.CALIBRATIONS["freiburg3"]


def camera_path() -> list[np.ndarray]:
    return [make_pose([0, 0.003 * i, 0], [0.01 * i, 0.03 * np.sin(i / 8), 0.004 * i]) for i in range(FRAMES)]


@pytest.fixture(scope="module")
def sequence_path(tmp_path_factory, texture):  # noqa: F811
    """A textured wall 2 m away, seen by a moving camera."""
    root = tmp_path_factory.mktemp("tum") / "rgbd_dataset_freiburg3_wall"
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    matrix = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])
    unit = 2.0 / 500
    plane = np.array([[unit, 0, -800 * unit], [0, unit, -600 * unit], [0, 0, 2.0], [0, 0, 1]])
    y, x = np.mgrid[0:480, 0:640]
    rays = np.stack([(x - CX) / FX, (y - CY) / FY, np.ones_like(x, float)], -1)
    color = cv2.applyColorMap(texture, cv2.COLORMAP_TWILIGHT)
    lists = {"rgb": [], "depth": [], "groundtruth": []}

    for index, pose in enumerate(camera_path()):
        time = 100 + index / 30
        name = f"{time:.6f}.png"
        cv2.imwrite(str(root / "rgb" / name), cv2.warpPerspective(color, matrix @ (invert(pose) @ plane)[:3], (640, 480)))
        depth = (2.0 - pose[2, 3]) / (rays @ pose[:3, :3].T)[..., 2]
        cv2.imwrite(str(root / "depth" / name), (depth * dataset.DEPTH_SCALE).astype(np.uint16))
        quaternion = matrices_to_quaternions(pose[None, :3, :3])[0]
        lists["rgb"].append(f"{time:.6f} rgb/{name}")
        lists["depth"].append(f"{time:.6f} depth/{name}")
        lists["groundtruth"].append(" ".join(f"{v:.6f}" for v in (time, *pose[:3, 3], *quaternion)))

    for name, lines in lists.items():
        (root / f"{name}.txt").write_text("# comment\n" + "\n".join(lines) + "\n")

    return root


class FakeDepthNetwork:
    """Correct shape, wrong scale: what a monocular network typically delivers."""

    revision = "fake"

    def __init__(self, name: str) -> None:
        pass

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return np.full(image.shape[:2], 2.4, np.float32)


def make_config(sequence_path, runs, **backend) -> AmariConfig:
    return config_from_dict(
        {
            "dataset": {"path": str(sequence_path)},
            "frontend": {"features": "orb"},
            "backend": {
                "mapping": {"iterations": 25, "max_gaussians": 12000, "new_gaussians": 5000},
                "information": {"min_eigenvalue": 0.0, "max_condition": 1e12},
                **backend,
            },
            "runs_dir": str(runs),
        }
    )


@pytest.fixture(scope="module")
def completed(sequence_path, tmp_path_factory):
    """Run everything once; the tests below inspect the result."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs an NVIDIA GPU")

    from amari.backend.pipeline import run_backend
    from amari.frontend import pipeline

    config = make_config(sequence_path, tmp_path_factory.mktemp("runs"))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "DepthEstimator", FakeDepthNetwork)
        frontend = pipeline.run_frontend(config)

    return config, frontend, run_backend(config, frontend)


def test_records_are_complete_and_ordered(completed):
    reader = RecordReader(completed[1])
    reader.validate()
    assert len(reader) == FRAMES
    assert [frame["frame_id"] for frame, _ in reader] == list(range(FRAMES))
    assert reader.manifest["config"]["frontend"]["features"] == "orb"
    np.testing.assert_array_equal(reader.image(3), TumSequence(completed[0].dataset).frame(3).image)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda run: (run / "rgb" / "000005.png").unlink(), "image is missing"),
        (lambda run: (run / "depth" / "000000.npz").unlink(), "keyframe depth is missing"),
        (lambda run: edit(run, "pose", lambda pose: 2 * pose), "invalid pose"),
        (lambda run: edit(run, "landmark_ids", lambda ids: ids[:-1]), "'landmark_ids' has"),
        (lambda run: edit(run, "matches", lambda m: m + 10_000), "a match refers to a feature that does not exist"),
    ],
)
def test_damaged_records_are_detected(completed, tmp_path, damage, message):
    copy = tmp_path / "run"
    shutil.copytree(completed[1], copy)
    damage(copy)
    with pytest.raises(InputError, match=message):
        RecordReader(copy).validate()


def edit(run, key, change) -> None:
    path = run / "frames" / "000004.npz"
    with np.load(path) as data:
        arrays = dict(data)
    arrays[key] = change(arrays[key])
    np.savez(path, **arrays)


def test_trajectory_is_accurate_and_the_scale_error_is_reported(completed):
    from amari.evaluation import evaluate_frontend

    result = evaluate_frontend(completed[1])["trajectory"]
    assert result["associated_poses"] == FRAMES
    assert result["ate_rmse_m"] < 0.01
    # The fake network overestimates depth by 2.4 / 2.0.
    assert result["scale_factor"] == pytest.approx(2.0 / 2.4, rel=0.05)
    assert result["ate_rmse_without_scaling_m"] > result["ate_rmse_m"]


def test_backend_metrics_and_recording(completed):
    from amari.evaluation import evaluate_backend
    from amari.viewer import write_recording

    _, frontend, backend = completed
    result = evaluate_backend(backend, frontend)
    assert result["rendering"]["withheld_frames"] == FRAMES // 10
    assert result["rendering"]["psnr_db"] > 15
    assert result["geometry"]["accuracy_median_m"] < 0.03
    # 80 bytes per Gaussian, and a budget of 12,000.
    assert 0 < result["memory"]["map_final_mb"] <= 12000 * 80 / 2**20
    assert result["memory"]["map_update_median_ms"] > 0 and result["memory"]["map_retrieval_median_ms"] > 0
    assert 0.5 < result["rendering"]["ssim"] <= 1
    # The wall is 2 m away; the scale correction undoes the factor of the fake network.
    assert result["depth"]["rmse_m"] < 0.1 and result["depth"]["coverage"] > 0.9
    assert "degradation" not in result  # Nothing to compare with yet.
    assert result["planning"]["requests"] >= 1

    recording = write_recording(frontend, backend, backend / "recording.rrd")
    assert recording.stat().st_size > 100_000


def test_replay_reaches_the_viewer_at_camera_speed(completed, tmp_path):
    import socket
    import time
    from urllib.parse import urlsplit
    from urllib.request import urlopen

    from amari.live import open_viewer
    from amari.records import RecordReader
    from amari.viewer import write_recording

    _, frontend, backend = completed
    frames = RecordReader(frontend).frames

    with open_viewer(browser=False) as viewer:
        assert urlopen(viewer.page).status == 200
        began = time.monotonic()
        recording = write_recording(frontend, backend, tmp_path / "live.rrd", viewer.relay)
        assert time.monotonic() - began >= frames[-1]["timestamp"] - frames[0]["timestamp"]

    assert recording.stat().st_size > 100_000
    assert viewer.process.poll() is not None

    with socket.socket() as probe:  # The server is gone, not only a script that started it.
        assert probe.connect_ex(("127.0.0.1", urlsplit(viewer.page).port)) != 0


def test_a_missing_browser_does_not_stop_the_run(monkeypatch):
    from amari import live

    def fail(*_, **__):
        raise OSError("Exec format error")

    monkeypatch.setattr(live.subprocess, "run", fail)
    monkeypatch.setattr(live.webbrowser, "open", fail)
    live._open_page("http://localhost:9090")


def test_viewer_shows_the_replaced_plan(monkeypatch):
    """A replan draws the old and the new path. A first plan replaces nothing."""
    from amari import viewer

    logged = {}

    class Recording:
        def log(self, entity, value):
            logged[entity] = value

    monkeypatch.setattr(viewer.rr, "LineStrips3D", lambda strips, **_: strips)
    monkeypatch.setattr(viewer.rr, "TextLog", lambda text, **_: text)
    old = {"status": "ok", "reason": "initial", "path": [[0, 0, 0], [1, 0, 0]], "length_m": 1.0, "planning_ms": 5.0}
    new = {**old, "reason": "blocked", "path": [[0, 0, 0], [0, 1, 0]]}

    viewer._log_plan(Recording(), old, None)
    assert logged["navigation/replaced_path"] == []

    viewer._log_plan(Recording(), new, old)
    assert logged["navigation/replaced_path"] == [old["path"]]
    assert logged["navigation/planned_path"] == [new["path"]]
    assert "blocked" in logged["status/events"]

    viewer._log_plan(Recording(), {**new, "status": "no_path", "path": []}, new)
    assert logged["navigation/planned_path"] == []
    assert "no path" in logged["status/events"]


def test_export_is_scored_by_the_testbench(completed, tmp_path):
    """The independent testbench must agree with the pipeline's own ATE."""
    from amari.evaluation import evaluate_backend
    from amari.export import export_run
    from amari_testbench.config import EvaluationConfig, ExperimentConfig
    from amari_testbench.evaluation import evaluate_run
    from amari_testbench.ingestion.run_loader import load_run, resolve_experiment

    _, frontend, backend = completed
    own = evaluate_backend(backend, frontend)["trajectory_after_revision"]
    exported = export_run(frontend, backend, tmp_path / "exported")
    run = load_run(exported)
    experiment = resolve_experiment(ExperimentConfig(), run.metadata, {})
    result = evaluate_run(run, experiment, EvaluationConfig())
    assert result.metrics.values["tracking/ate_rmse_m"] == pytest.approx(own["ate_rmse_m"], abs=1e-4)


def test_runs_are_tracked_completely_and_once(completed):
    import mlflow

    from amari.evaluation import evaluate_backend, evaluate_frontend
    from amari.tracking import database_uri, track, web_pages

    config, frontend, backend = completed
    own = evaluate_frontend(frontend)
    evaluate_backend(backend, frontend)
    run_id = track(config, "amari_run", "wall", frontend, backend)
    assert track(config, "amari_run", "wall", frontend, backend) == run_id
    assert track(config, "amari_run", "other label", frontend, backend) != run_id

    client = mlflow.MlflowClient(database_uri(config))
    run = client.get_run(run_id)
    metrics = run.data.metrics
    assert run.info.status == "FINISHED"
    assert run.data.tags["sequence"] == "freiburg3_wall"
    assert "freiburg3_wall" in run.inputs.dataset_inputs[0].dataset.name
    assert metrics["trajectory/ate_rmse_m"] == pytest.approx(own["trajectory"]["ate_rmse_m"])
    assert {"rendering/psnr_db", "geometry/f_score_5cm", "planning/requests"} <= set(metrics)

    page = f"http://host/#/experiments/{run.info.experiment_id}/runs?workflowType=machine_learning"
    assert web_pages(config, "http://host") == {"amari_run": page}

    # The passes took this long, although logging takes only a moment.
    passes = [json.loads((path / "manifest.json").read_text())["wall_time_s"] for path in (frontend, backend)]
    assert (run.info.end_time - run.info.start_time) / 1000 == pytest.approx(sum(passes), abs=0.01)

    # Curves cover every frame, and agree with the final value.
    errors = client.get_metric_history(run_id, "per_frame/position_error_m")
    assert [point.step for point in errors] == list(range(FRAMES))
    rmse = np.sqrt(np.mean([point.value**2 for point in errors]))
    assert rmse == pytest.approx(own["trajectory"]["ate_rmse_m"], rel=1e-6)
    series = ("reprojection_rmse_px", "rpe_translation_m", "psnr_db_online", "depth_rmse_m", "map_mb", "backend_ms")
    assert {f"per_frame/{name}" for name in series} <= set(metrics)
    assert {f"statistics/map_mb_{name}" for name in ("mean", "median", "p95")} <= set(metrics)
    assert "performance/end_to_end_offline_fps" in metrics

    # Drift per frame agrees with the final value as well.
    drift = [point.value for point in client.get_metric_history(run_id, "per_frame/rpe_translation_m")]
    assert len(drift) == FRAMES - 30
    assert np.sqrt(np.mean(np.square(drift))) == pytest.approx(own["trajectory"]["rpe_translation_m"], rel=1e-6)

    for excluded in ("gaussians", "gpu", "rss", "info_", "well_constrained", "eigenvalue"):
        assert not [name for name in metrics if excluded in name]

    artifacts = {item.path for item in client.list_artifacts(run_id)}
    assert {"config.json", "per_frame.csv", "frontend", "backend", "renders"} <= artifacts


def test_pruned_map_is_compared_with_the_unpruned_one(completed):
    """Runs last on the shared directory, because it adds the unpruned run."""
    from dataclasses import replace

    from amari.backend.pipeline import run_backend
    from amari.evaluation import evaluate_backend, is_current, unpruned_run
    from amari.tracking import final_metrics, per_frame_series

    config, frontend, backend = completed
    evaluate_backend(backend, frontend)
    assert is_current(backend)

    mapping = replace(config.backend.mapping, storage="flat", policy="no_pruning", max_gaussians=None)
    unpruned = run_backend(replace(config, backend=replace(config.backend, mapping=mapping)), frontend)
    assert unpruned == unpruned_run(backend, json.loads((backend / "manifest.json").read_text()))

    own = evaluate_backend(unpruned, frontend)
    assert own["memory"]["compression_ratio"] == 1 and set(own["degradation"].values()) == {0.0}
    assert np.isnan(own["memory"]["map_retrieval_median_ms"])  # A flat map retrieves nothing.

    assert not is_current(backend)  # Now there is something to compare with.
    result = evaluate_backend(backend, frontend)
    assert is_current(backend)
    expected = own["memory"]["map_final_mb"] / result["memory"]["map_final_mb"]
    assert result["memory"]["compression_ratio"] == pytest.approx(expected)
    assert result["degradation"]["ate_rmse_m_change"] == 0
    difference = result["rendering"]["psnr_db"] - own["rendering"]["psnr_db"]
    assert result["degradation"]["psnr_db_change"] == pytest.approx(difference)
    assert per_frame_series(frontend, backend)["compression_ratio"].iloc[-1] == pytest.approx(expected)
    assert final_metrics(frontend, backend)["memory/compression_ratio"] == pytest.approx(expected)


def test_withheld_frames_are_never_mapped(completed):
    withheld = set(json.loads((completed[2] / "manifest.json").read_text())["withheld_frames"])
    with np.load(completed[2] / "final_gaussians.npz") as data:
        assert withheld and not withheld & set(np.unique(data["anchor"]).tolist())


def test_backend_never_reads_ground_truth(completed, sequence_path, tmp_path, monkeypatch):
    """Both passes must work, with identical results, when no reference data exists."""
    from amari.backend.pipeline import run_backend
    from amari.frontend import pipeline

    blind = tmp_path / sequence_path.name
    shutil.copytree(sequence_path, blind)
    shutil.rmtree(blind / "depth")
    (blind / "depth.txt").unlink()
    (blind / "groundtruth.txt").unlink()
    monkeypatch.setattr(pipeline, "DepthEstimator", FakeDepthNetwork)
    config = make_config(blind, tmp_path / "runs")
    frontend = pipeline.run_frontend(config)
    run_backend(config, frontend)

    for (_, a), (_, b) in zip(RecordReader(completed[1]), RecordReader(frontend)):
        np.testing.assert_array_equal(a["pose"], b["pose"])


def test_missing_sequence_is_an_input_error(tmp_path):
    with pytest.raises(InputError, match="not a TUM sequence"):
        TumSequence(config_from_dict({"dataset": {"path": str(tmp_path)}}).dataset)
