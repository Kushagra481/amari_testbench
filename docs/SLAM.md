# Amari SLAM pipeline

Monocular RGB SLAM with ORB and weather-adaptive MoE features, Fisher
information diagnostics, a memory-bounded 3D Gaussian map, an occupancy map and
A* planning. Measured results are in [RESULTS.md](RESULTS.md).

## How it runs

```
pass 1  RGB -> ORB + MoE -> matching, RANSAC -> pose, keyframes, local BA -> records on disk
pass 2  records -> information analysis -> Gaussian map -> occupancy map -> A* -> results
after   evaluation against ground truth, Rerun recording, MLflow
```

The passes run **one after the other**, never at the same time, so that a
laptop GPU suffices. Pass 2 replays the records in time order and at frame *t*
uses only what pass 1 knew at frame *t*. The recording therefore looks like one
system, but it is a replay. Stage latencies are measured; live operation is not
demonstrated.

| Stage | Module |
|---|---|
| Input, undistortion, synthetic weather | `dataset.py`, `weather.py` |
| ORB and MoE features with provenance | `frontend/features.py`, `moe/` |
| Matching and epipolar RANSAC | `frontend/matching.py` |
| Motion model, PnP, keyframes, bundle adjustment | `frontend/tracker.py`, `cpp/amari_core.cpp` |
| Stored records and their validation | `records.py` |
| Fisher information diagnostics | `information.py` |
| Gaussian map (gsplat) | `backend/mapper.py` |
| Gaussian and spatial layer, archive, pruning | `backend/store.py` |
| Occupancy map, A*, replanning | `backend/navigation.py` |
| Offline metrics, defined in [METRICS.md](METRICS.md) | `evaluation.py` |
| Rerun, MLflow, experiments, testbench export | `viewer.py`, `live.py`, `tracking.py`, `experiments.py`, `export.py` |

## Run

[COMPUTE.md](COMPUTE.md) has the steps. In addition:

```bash
PY=~/amari/venv/bin/python
$PY run_slam.py run --set dataset.max_frames=100      # any setting can be overridden
$PY run_slam.py run --export data/input/tum_fr1_desk  # also write the testbench's input format
$PY -m pytest tests/slam
```

Results go to `~/amari/runs` (`runs_dir`). Directory names contain a hash of the
settings and the code, so existing runs are reused; `--force` repeats them. The
depth network (Depth Anything V2, metric indoor, small) is downloaded from
Hugging Face at first use.

## Configuration

Defaults are in `config/amari.yaml`; every setting is documented in
`src/amari/config.py`. Unknown keys are errors.

## What is stored

Frontend runs hold per frame: the RGB image, keypoints with source, ORB and MoE
descriptors, matches with RANSAC result, landmark ids, pose inliers, predicted
and estimated pose, motion model state, information matrix, router output and
trust map; plus depth for keyframes and a manifest with configuration, model
hashes, versions and timings. A run is renamed to its final name only after
validation. Backend runs hold a per-frame timeline, plans, renders of withheld
frames, map snapshots and the final maps.

## Design decisions

**Scale.** One camera cannot measure scale. A depth network provides an
approximate one, and a weak prior in bundle adjustment holds it. Evaluation
aligns with a similarity transform and always reports the scale factor and the
error without scaling.

**Ground truth.** Only evaluation and the viewer's grey reference path read it.
A test deletes all reference data and checks that poses stay identical. The one
other use of sensor depth is to *render* synthetic fog onto the input image.

**Information.** The pose information matrix is JᵀWJ, with translation scaled by
the median depth to make units comparable. Rank, smallest eigenvalue, condition
number and log-determinant are recorded. A keyframe whose pose is too uncertain
adds neither Gaussians nor occupancy. `backend.information.enabled=false`
switches this off. No information geometry is used.

**Pruning.** All policies share one budget over GPU and CPU memory together.
`fifo` deletes the oldest Gaussians, `opacity` the most transparent, and
`information_aware` those whose position has the least influence on rendered
images: the trace of JᵀJ of the render with respect to the Gaussian centre,
estimated with random probes.

**Storage.** Regions of 0.5 m that no current view needs move to CPU memory and
return when seen again.

**Viewer.** `run` streams the stored run to a Rerun page in the browser, at most at
camera speed, and writes the same data to `recording.rrd`. The browser is used because
the native Rerun window does not start under WSL2. One Rerun recording holds both passes on shared frame and time
axes, so any selected frame shows its features, map, pose and plan together. On
a replan the replaced path stays visible in purple and the event is listed with
its reason. The Gaussian and navigation maps change at snapshots, every fifth
keyframe used for mapping; renders appear for withheld frames.

**Navigation.** The camera is hand-held, so planning is 3D, for a sphere. The
recorded camera does not follow the plan; leaving it triggers a replan.

## Limits

- No loop closure or relocalization. Old landmarks are matched again when they
  reappear, which only works while drift is small.
- The MoE was trained on clear images with *synthetic* weather. Nothing here
  shows how it performs in real rain, snow, fog or night.
- Tracker settings were tuned on `freiburg3_long_office_household`, on which the
  MoE was also trained. Results are reported on `freiburg1_desk`. One exception:
  a first run there exposed two mapping bugs (black borders from undistortion,
  too many new Gaussians in small gaps). The fixes were tuned on freiburg3 only.
- Sophus and OMPL are not used: the few SE(3) operations and the grid search
  needed are small, tested parts of the C++ core.
