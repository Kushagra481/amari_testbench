# Amari SLAM testbench

Evaluates memory-management policies for Gaussian SLAM. It reads files exported by a SLAM system, computes
tracking, reconstruction, memory, runtime and information metrics, and compares policies on the same sequence.

The testbench itself does **not** implement SLAM or any pruning policy. Policies are labels attached to exported runs:
`no_pruning`, `fifo`, `opacity`, `geometry_based`, `information_aware`.

This repository also contains the **Amari SLAM pipeline** itself (`src/amari`,
`run_slam.py`): see [docs/SLAM.md](docs/SLAM.md) for setup and design and
[docs/RESULTS.md](docs/RESULTS.md) for measured results. The rest of this page
is about the evaluation testbench, which scores exported runs of any system.

![Amari SLAM replay in Rerun: features, Gaussian map, navigation map, renders and diagnostics](docs/media/amari_slam.gif)

*The full TUM `freiburg1_desk` run (613 frames) in Rerun, at twice camera speed.
Blue is the estimated trajectory, orange the planned path, gray the ground
truth (shown for comparison only). This is a replay: frontend and backend ran
one after the other, slower than real time. Images from the
[TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), CC BY 4.0.*

## Setup

Python 3.10 or newer. Run all commands from this directory.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.lock.txt` holds the exact versions the tests were run against (Python 3.11, Windows).

## Quick start

```powershell
python run_evaluation.py --generate-synthetic         # 5 policies x 3 runs in data/synthetic
python run_evaluation.py --suite data/synthetic       # evaluate and compare all of them
```

Inspect the results:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
python run_evaluation.py --view results/SYNTHETIC__room_loop__fifo__fifo_run_001 results/SYNTHETIC__room_loop__information_aware__information_aware_run_001
```

> **Synthetic numbers are invented.** They exist to exercise the tooling and say nothing about how real policies
> perform. Generated runs are tagged `synthetic`, and their plots are labelled `[SYNTHETIC DATA]`.

> **Why not `--backend-store-uri ./mlruns`?** Recent MLflow versions refuse the plain-file backend unless
> `MLFLOW_ALLOW_FILE_STORE=true` is set. Metadata therefore goes to `mlflow.db`, and artifacts to `mlruns/`.

## Workflows

**One run.** `data/input/` contains two small example exports.

```powershell
python run_evaluation.py --input data/input/run_001 --policy information_aware --baseline data/input/baseline_001
```

`--baseline` takes one or more `no_pruning` runs. Without it, memory reductions are reported as unavailable.

**A full experiment.** Put every run in one directory, each with a `run.yaml` naming its policy, then use `--suite`.
Repetitions are simply additional run directories. The `no_pruning` runs found there become the baseline.

```
data/input/fr1_desk/
    no_pruning_1/   no_pruning_2/   no_pruning_3/
    fifo_1/         fifo_2/         fifo_3/
    information_aware_1/            ...
```

**Compare results evaluated earlier.**

```powershell
python run_evaluation.py --compare results/RESULT_A results/RESULT_B
```

**In MLflow**, open the experiment `amari-slam-memory`, group by the tag `policy`, or select runs and press
*Compare*. Metrics under `per_frame/` are time series that can be overlaid. Useful filter:
`tags.run_type = 'evaluation' and tags.synthetic = 'false'`.

### When runs are not comparable

A comparison stops with an error if runs differ in dataset, sequence, ground-truth files, frame count or scoring
settings. It continues with a warning if managed policies used different memory budgets, if different kinds of
cloud were scored, if a policy has only one run, or if there is no baseline.

## Export format

One directory per run. **Every file is optional**: metrics whose inputs are missing are listed as unavailable, with
the reason, and everything else is still computed. A file that is present but malformed is an error.

| File | Content |
| --- | --- |
| `trajectory_gt` `.csv` `.txt` `.npy` | Ground-truth camera poses |
| `trajectory_est` `.csv` `.txt` `.npy` | Estimated camera poses |
| `metrics` `.csv` `.npz` | Per-frame measurements |
| `reconstruction` `.ply` `.npy` | Reconstructed point cloud |
| `gaussians` `.ply` `.npy` | Gaussian centres, scored only if there is no `reconstruction` |
| `ground_truth` `.ply` `.npy` | Reference cloud, ideally with normals |
| `information` `.npz` | Information matrices |
| `run.yaml` | Metadata |

### Trajectories

```
timestamp,tx,ty,tz,qx,qy,qz,qw
```

- Poses are camera-to-world (`T_world_camera`), in metres and seconds. Quaternions are x, y, z, w.
- Both trajectories must use the same clock and the same camera axes. A constant mounting offset between the two
  shows up as rotation error.
- `.txt` is the TUM RGB-D format, so `groundtruth.txt` can be used after renaming.
- Without quaternions, only position metrics are computed. RPE and rotation errors become unavailable.
- Write `nan` for frames in which tracking was lost. These poses are dropped with a warning.

### Per-frame metrics

Only `frame` and `timestamp` are required.

| Column | Unit | Meaning |
| --- | --- | --- |
| `frame`, `timestamp` | -, s | Strictly increasing |
| `tracking_ms`, `mapping_ms`, `memory_ms` | ms | Stage durations |
| `active_gaussians`, `archived_gaussians` | count | On the GPU / in the CPU archive |
| `gpu_mem_mb` | MB | GPU memory in use |
| `cpu_archive_mb` | MB | Archive size as stored |
| `cpu_archive_raw_mb` | MB | Size of the same archive if it were uncompressed |
| `info_logdet_before`, `info_logdet_after` | nats | Log-determinants around a memory operation |
| `info_state_dim` | - | Dimension of that state |

- **1 MB = 1024² bytes.** With PyTorch, use `torch.cuda.memory_allocated() / 1024**2`, and use the same call for
  every policy.
- **Leave a cell empty if a stage did not run**; write `0` only for a measured zero. Mean mapping latency is the mean
  over frames that have a value.
- GPU work is asynchronous: call `torch.cuda.synchronize()` before reading a timer.
- `no_pruning` runs should export `memory_ms = 0`, so that stage sums stay comparable.

### Information matrices

`information.npz` holds `timestamps` (K,), `before` (K, d, d) and `after` (K, d, d). If present, it takes precedence
over the log-determinant columns.

### run.yaml

```yaml
experiment:
  dataset: TUM_RGBD
  sequence: fr1_desk
  policy: information_aware
  memory_budget_mb: 4096
  pruning_threshold: 0.05
  merge_threshold: 0.01
  compression: {method: quantization, bits: 8}
  slam: {keyframe_interval: 5}       # anything worth recording

repetition: 1
seed: 0
wall_time_s: 48.2                    # required for execution time and FPS

# estimated_world:     the map shares the estimated trajectory's frame (assumed if omitted)
# ground_truth_world:  the map is already in the ground-truth frame
reconstruction_frame: estimated_world

# Required for information metrics. Declare true only what your system guarantees.
information:
  same_state: true
  same_linearization_point: true
  same_gauge: true
  gauge_dim: 0                       # 0: gauge fixed by a prior; 6: gauge-free
  state_dim: 6                       # only if info_state_dim is not exported
```

Unknown keys are rejected, so a typo cannot silently disable a setting. Command-line flags override `run.yaml`, which
overrides `config/default.yaml`.

## Metrics

Names end in their unit. Anything that cannot be computed is absent from `metrics` and appears in `unavailable` with
a reason. It is never estimated or set to zero.

### Tracking

Each estimated pose is paired with the nearest ground-truth pose within `max_time_difference_s`, one to one.

| Metric | Definition |
| --- | --- |
| `ate_rmse_m` | RMSE of camera positions after rigid SE(3) alignment (Umeyama, **no scale**) |
| `translation_error_*_m` | Mean, median and maximum of the same position errors |
| `rotation_error_*_deg` | Geodesic angle between aligned and true orientation |
| `rpe_translation_*_m`, `rpe_rotation_*_deg` | Error of the relative motion over `rpe_delta_frames` poses |
| `association_pct` | Share of estimated poses that could be paired |

- Fewer than three pairs, or a stationary camera: ATE is unavailable.
- Motion along a straight line: ATE is reported, but rotation about the line cannot be observed. Rotation errors are
  unavailable, and so is map scoring in the estimated frame.
- RPE leaves out pairs that span a tracking gap.
- **Always read ATE together with `associated_poses`**: a tracker that fails early is only scored on what it produced.

### Memory

| Metric | Definition |
| --- | --- |
| `active_gaussians_*`, `archived_gaussians_mean`, `gpu_*_mb`, `cpu_archive_peak_mb` | Mean or peak over frames |
| `total_peak_mb` | Peak over frames of GPU + CPU archive |
| `archive_compression_ratio` | `cpu_archive_raw_mb / cpu_archive_mb` at the last frame with a non-empty archive |
| `*_reduction_pct` | `100 * (1 - run / mean(baselines))` |
| `frames_over_budget_pct` | Share of frames with GPU memory above the budget |

`gpu_peak_reduction_pct` also rewards moving data to the CPU. `total_peak_reduction_pct` does not.

### Runtime

`tracking_mean_ms`, `tracking_p95_ms`, `mapping_mean_ms` and `memory_manager_mean_ms` cover frames in which the stage
ran. `total_execution_s` and `fps` need `wall_time_s`. `stage_time_sum_s` is reported separately and is not an
execution time, because stages may overlap.

### Information

For information matrices A (before) and B (after) with r = d − `gauge_dim` observable directions:

| Metric | Definition |
| --- | --- |
| `retention_ratio_*` | `(det B / det A)^(1/r)`: geometric mean, over directions, of the information kept |
| `logdet_change_mean_nats` | Mean of `logdet B − logdet A` |
| `loss_mean_nats`, `loss_max_nats` | Mean and maximum of `logdet A − logdet B` |

- A and B must be **joint** matrices of the whole state. Fisher information of individual Gaussians must not simply be
  added up: Gaussians are correlated through the camera poses.
- With `gauge_dim` > 0, both matrices are projected onto the observable subspace of A. If you export log-determinants
  instead of matrices, compute them on that subspace yourself.
- If an operation wipes out a state direction, its retention is 0 and the log-determinant metrics are unavailable,
  because the loss is unbounded.
- Losses are not summed over time, since operations at different times refer to different states.

### Reconstruction

The map is first moved into the ground-truth frame using the trajectory alignment, or used as is if
`reconstruction_frame: ground_truth_world`. Both clouds are then downsampled to `voxel_size_m`.

| Metric | Definition |
| --- | --- |
| `accuracy_mean_m` | Mean distance from reconstruction to ground truth |
| `completeness_mean_m` | Mean distance from ground truth to reconstruction |
| `chamfer_m` | Average of the two (unsquared) |
| `point_to_point_rmse_m` | RMSE of the reconstruction-to-ground-truth distances |
| `point_to_plane_rmse_m` | The same, measured along ground-truth normals |
| `precision_at_*`, `recall_at_*`, `f_score_at_*` | Share of points within each threshold, and their harmonic mean |

- Accuracy is limited by the point spacing of the ground truth. Do not use thresholds below that spacing.
- Recall counts ground truth the camera never saw. Crop the reference cloud to the observed region if absolute values
  matter.
- `--registration icp` refines the fit before scoring. It can hide real drift between trajectory and map, so it is off
  by default and adds a warning.
- Because the trajectory defines the map's alignment, tracking error also affects reconstruction scores.

## Results

```
results/<dataset>__<sequence>__<policy>__<run>/
    summary.json             metrics, unavailable metrics, warnings, versions, input hashes
    per_frame_metrics.csv    raw columns, plus computed ones prefixed derived_
    reconstruction.json      reconstruction details and metrics
    config.yaml              configuration used
    raw/                     copies of the tabular inputs and run.yaml
    plots/                   trajectory, errors, memory, performance
    recording.rrd            Rerun recording

results/comparison__<dataset>__<sequence>/
    comparison_runs.csv      one row per run
    comparison_policies.csv  n, mean, sample std, min, max per policy and metric
    comparison.png           headline metrics
```

All of this is uploaded to MLflow as well. Input point clouds are not copied; their SHA-256 is in `summary.json`.
Evaluating the same run again replaces its result directory but adds a new MLflow run.

## Tests

```powershell
python -m pytest
```

Expected values come from closed-form cases: a rigidly moved trajectory must have zero ATE, constant drift must give a
known RPE, a shifted plane must give a known distance, and scaled matrices must give a known retention.

## Layout

```
run_evaluation.py            entry point
config/default.yaml          configuration, with comments
src/amari_testbench/
    cli.py                   commands
    config.py                typed configuration
    ingestion/               file loading and validation
    metrics/                 metric computation, no file access
    evaluation.py            one run -> metrics
    comparison.py            many runs -> policy statistics, fairness checks
    reporting.py             result files
    visualization/           Matplotlib figures, Rerun recordings
    tracking/                MLflow
    synthetic_data.py        test-data generator
tests/
```
