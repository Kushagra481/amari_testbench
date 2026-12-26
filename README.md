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

## Run it

You need [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and `git`. No GPU, WSL, dataset or training: the
finished run is part of this branch. On Windows, use **PowerShell**, not WSL.

**1. Get this branch** (about 150 MB)

```powershell
git clone --depth 1 --branch amari-metrics https://github.com/Kushagra481/amari_testbench.git amari-metrics
cd amari-metrics
```

**2. Play the run**

```powershell
uv run demo.py
```

A Rerun window opens and plays the run from the first frame. The first start also downloads the viewer, so it takes
longer. Close the window to end it; run the command again to start over.

Without `uv`, with Python 3.10 or newer: `pip install rerun-sdk==0.47.0`, then `python demo.py`.

### Controls

- **Pause and play:** the button at the bottom left.
- **Go to any moment:** drag the marker on the time line at the bottom. All panels follow.
- **3D views:** drag to turn, right-drag to move, scroll to zoom.
- **Enlarge a panel:** the arrows at its top right.

### What you see

| Panel | What it shows |
| --- | --- |
| Frontend | Camera image. Dots: ORB (blue) and MoE (orange) points. Lines: accepted (green) and rejected (red) matches |
| Reference, Rendered, Error | An image kept out of the map, the same view rendered from the map, and the difference |
| Map and localization | The Gaussian map, the camera, its path (blue), the plan (orange), the previous plan (purple). Boxes: map regions on the GPU (orange) or in CPU memory (gray) |
| Navigation | Obstacles (gray), free space (green), the goal and the plan |
| Right column, top | Current numbers, latest planner events |
| Right column, tabs | **Localization**: errors over time. **Reconstruction**: image and depth quality. **Memory**: map size, compression, latencies. **Performance**: time per frame and for the whole run |

The demo is a replay of a run that was computed earlier; it computes nothing itself.

### If something goes wrong

| Problem | Solution |
| --- | --- |
| `the Rerun window does not start under WSL2` | Run the command in PowerShell |
| `destination path ... already exists` | You have a folder of that name. Use another name at the end of the `git clone` line, and in `cd` |
| `Failed to spawn: demo.py` | You are in another folder or branch. `cd` into the folder from step 1 |
| `uv` is not recognized | Install it with `winget install astral-sh.uv`, then open a new PowerShell window |
| The window closes with a graphics error | Update the graphics driver |

## What is in this branch

| Path | Content |
| --- | --- |
| `demo.py` | Plays the finished run |
| `demo/freiburg1_desk.rrd` | Recording of the full run, 613 frames (93 MB) |
| `checkpoints/` | Trained weights of the learned features (22 MB) |
| `src/`, `cpp/`, `run_slam.py` | The SLAM system that computed the run |

## More

- [Compute a run yourself](docs/COMPUTE.md): setup, what happens during a run, experiments, optional training. Needs an
  NVIDIA GPU and Linux or WSL2
- [Results](docs/RESULTS.md): measured numbers, and what they do and do not show
- [Metrics](docs/METRICS.md): definitions, units, and what is not available
- [Pipeline](docs/SLAM.md): design, configuration, stored data, limits
- [Evaluation testbench](docs/TESTBENCH.md): scores runs exported by any SLAM system
