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

## Watch it now

This branch contains a finished run and the trained weights. To see the run, in PowerShell:

```powershell
git clone --depth 1 --branch amari-demo https://github.com/Kushagra481/amari_testbench.git
cd amari_testbench
uv run demo.py
```

That is all: no GPU, WSL, dataset or training. A Rerun window opens and plays the run from the first frame. `uv` installs
the viewer by itself the first time. Without `uv`: `pip install rerun-sdk==0.47.0`, then `python demo.py`.

The rest of this page is only needed to compute a run yourself.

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
~/amari/venv/bin/python run_slam.py run
```

This uses ORB and the learned features, with the trained weights from `checkpoints/`. It computes both passes, prints the measured errors, and
then opens the Rerun viewer in your browser. There the run plays like a live system, at camera speed or as fast
as the browser can draw: features, map, robot and plan appear frame by frame. You can pause, go back to any frame, and
turn the 3D views. Ctrl+C in the terminal ends it. [What happens during the run](#what-happens-when-you-run-it) is
explained below.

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

### Training (optional)

The trained weights are included. To train them again on `freiburg3`, which replaces the included file:

```bash
PYTHONPATH=src ~/amari/venv/bin/python -m amari.moe.train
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

## What happens when you run it

### Setup (once)

- `setup_env.sh` creates a Python environment in `~/amari/venv`, installs PyTorch, gsplat and the other packages,
  compiles the C++ core (pose optimization and A*), and renders one test Gaussian to check the GPU.
- `download_data.sh` puts the two TUM sequences in `~/amari/data/tum` and downloads two small pretrained networks.

### `run_slam.py run`

The command does five things, one after the other:

```
camera images ──> 1. frontend ──> files on disk ──> 2. backend ──> 3. evaluation ──> 4. MLflow ──> 5. viewer
                  where am I?                       what is around me,                             watch it
                                                    where can I go?
```

**1. Frontend: where is the camera?** About 2 to 4 minutes. For each of the 613 images, in order:

1. Find distinctive points with ORB and, if selected, with the learned MoE network.
2. Match them with the previous image, and discard matches that do not fit one camera motion (RANSAC).
3. Predict the new position from the last motion, then correct it with the 3D points known so far.
4. At least every sixth image, or earlier if too few known points are left in view, make it a *keyframe*: estimate its
   depth with a neural network, add new 3D points, and refine the most recent keyframes together.
5. Save everything to disk.

The terminal shows `frontend: frame 100/613, ... inliers`. Inliers are the points that agree with the position; more is
better. The first run also downloads the depth network.

**2. Backend: what is around, and where can the robot go?** About 1.5 to 3.5 minutes. It reads the saved files in time
order, and at each image knows only what the frontend knew at that moment:

1. Check how reliable the position is (Fisher information). Unreliable keyframes add nothing to the map.
2. For each keyframe, add 3D Gaussians where the map is still empty, and optimize them until the map looks like the
   recent images. Above 40,000 Gaussians, remove the least useful ones. Move parts that are out of view from GPU to CPU
   memory.
3. Update a separate map of free and occupied space, in cells of 8 cm.
4. Plan a path with A* from the camera to the goal, which is the starting point. Plan again when the camera is more than
   25 cm off the path, or when a new obstacle blocks it.
5. Keep every tenth image out of the map, and render it from the map instead. That shows how good the map is.

The terminal shows `backend: frame 100/613, ... Gaussians`.

The two passes never run at the same time, so a laptop GPU is enough.

**3. Evaluation.** Only now is the ground truth read. Two blocks of numbers appear, first for the frontend, then for the
backend. The most important ones:

| Number | Meaning | Better |
| --- | --- | --- |
| `ate_rmse_m` | Position error over the whole path, in metres | lower |
| `rpe_translation_m` | Drift within one second, in metres | lower |
| `psnr_db` | How closely renders match the real images | higher |
| `f_score_5cm` | How correct and complete the 3D shape is, within 5 cm (0 to 1) | higher |
| `latency_mean_ms` | Time to plan one path | lower |
| `peak_gpu_mb` | Most GPU memory used | lower |

**4. MLflow.** Settings and results are stored in `~/amari/runs/mlflow.db`, so that runs can be compared later.

**5. Viewer.** The browser opens, and the stored run plays from the first image. Nothing is computed any more; this is a
replay.

| Panel | What it shows |
| --- | --- |
| Frontend | Camera image. Dots: ORB (blue) and MoE (orange) points. Lines: accepted (green) and rejected (red) matches |
| Reference, Rendered, Error | An image kept out of the map, the same view rendered from the map, and the difference |
| Map and localization | The Gaussian map, the camera, its path (blue), the plan (orange), the previous plan (purple). Boxes: map regions on the GPU (orange) or in CPU memory (gray) |
| Navigation | Obstacles (gray), free space (green), the goal and the plan |
| Right column | Current numbers, latest planner events, Gaussians, memory, time per stage, information |

The map grows in steps, because it is stored for the viewer only at every fifth keyframe. The program waits until you
press Ctrl+C.

**The second time** the same command skips steps 1 and 2 and opens the viewer in under a minute. Changing a setting
repeats only what depends on it: a mapping or planning setting repeats the backend, a feature setting repeats both.

Everything is stored in `~/amari/runs`: `frontend/` and `backend/` with one directory per configuration. The backend
directory also holds `recording.rrd`, which contains the complete replay.

### The other commands

- `python -m amari.moe.train` trains the MoE network on `freiburg3` and writes it to `checkpoints/`.
- `run_slam.py suite ...` repeats steps 1 to 4 for each variant that is compared, without the viewer, and prints a
  table. The `frontend` suite runs only the frontend, in 15 variants, so it takes the longest.
- `run_slam.py report` writes the tables of the finished suites to `docs/RESULTS.md`. It computes nothing new.
- `run_slam.py mlflow` starts a local web page with all tracked runs.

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
