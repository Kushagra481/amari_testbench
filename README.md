# Amari SLAM

Monocular RGB SLAM with ORB and learned features, a memory-bounded 3D Gaussian map and path planning, evaluated on the
real [TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).

[![Amari SLAM replay in Rerun: features, Gaussian map, navigation map, renders and diagnostics](docs/media/amari_slam.gif)](docs/media/amari_slam.mp4)

**[Watch the full-quality video (MP4, camera speed)](docs/media/amari_slam.mp4)**

*The full TUM `freiburg1_desk` run (613 frames) in Rerun, at twice camera speed.
Blue is the estimated trajectory, orange the planned path, purple the plan it
replaced, green dots free space, gray the ground truth (shown for comparison
only). This is a replay: frontend and backend ran one after the other, slower than real time. Images from the
[TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), CC BY 4.0.*

## Run it on TUM data

You need an NVIDIA GPU, Linux or WSL2, `uv` and `g++`. On Windows, open WSL2 first by typing `wsl` in this directory. All
commands run in that Linux shell, from the repository root.

**1. Install, and download the data** (1.8 GB: `freiburg1_desk` for testing, `freiburg3_long_office_household` for
training)

```bash
bash scripts/setup_env.sh
bash scripts/download_data.sh
```

**2. Run SLAM on `freiburg1_desk`**

```bash
~/amari/venv/bin/python run_slam.py run --set frontend.features=orb
```

This uses ORB features only, so it works right away. It computes both passes, prints the measured errors, and
then opens the Rerun viewer in your browser. There the run plays like a live system, at camera speed or as fast
as the browser can draw: features, map, robot and plan appear frame by frame. You can pause, go back to any frame, and turn the 3D views. Ctrl+C in the terminal ends it.

The first run takes several minutes before the viewer opens. After that, the same command reuses the stored results and
replays them. `--no-view` skips the viewer and only writes the recording.

**3. See the metrics in MLflow**

```bash
~/amari/venv/bin/python run_slam.py mlflow
```

It prints one link per experiment. Use the one for `amari_run`, and click the run, then *Model metrics*. Type `per_frame`
in the search box to see the curves over the sequence.

> If MLflow says *"Send your first trace"*, it is in GenAI mode, which does not show these runs. Switch to **Model
> training** at the top left. The printed links do that already.

### With the learned (MoE) features

The trained weights are not in the repository. Train them once on `freiburg3`, then run the default configuration:

```bash
PYTHONPATH=src ~/amari/venv/bin/python -m amari.moe.train
~/amari/venv/bin/python run_slam.py run
```

### The experiments behind the results

```bash
~/amari/venv/bin/python run_slam.py suite frontend    # ORB, MoE and both, in five conditions
~/amari/venv/bin/python run_slam.py suite mapping     # storage and pruning policies
~/amari/venv/bin/python run_slam.py suite planning    # static and incremental map
~/amari/venv/bin/python run_slam.py report            # writes docs/RESULTS.md
```

All of them use `freiburg1_desk`. Fog, night, rain and snow are effects rendered onto its images; `clean` is the
original recording. Runs that already exist are reused; `--force` repeats them.

## What MLflow records

| Where | What |
| --- | --- |
| Experiments | `amari_run` for single runs; `amari_frontend`, `amari_mapping`, `amari_planning` for the suites |
| Dataset, tags | TUM sequence, condition, features, pruning policy, directories of the stored run |
| Parameters | Every setting, and the hashes of the network weights |
| Metrics | Final scores, such as `trajectory/ate_rmse_m` and `rendering/psnr_db` |
| Metrics `per_frame/...` | One curve per measurement: position error, inliers, Gaussians, memory, latency, information |
| Artifacts | Configuration, evaluation, per-frame table, plans, sample renders |

Each stored run appears once, with the time and duration of its computation. The database is `~/amari/runs/mlflow.db`.

## More

- [Results](docs/RESULTS.md): measured numbers, and what they do and do not show
- [Pipeline](docs/SLAM.md): design, configuration, stored data, limits
- [Evaluation testbench](docs/TESTBENCH.md): scores runs exported by any SLAM system

## Tests

```bash
~/amari/venv/bin/python -m pytest
```
