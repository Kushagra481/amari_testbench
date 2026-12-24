# Results

TUM `freiburg1_desk`, 613 frames, monocular RGB, RTX 3070 Ti Laptop. One run per
variant on one sequence, so small differences are not significant. Weather is
synthetic. ATE and RPE are errors of the online poses after similarity (scale)
alignment; the scale factor shows how far off the estimated scale was.

What the measurements say:

- **ORB alone has the lowest ATE in four of five conditions.** ORB+MoE is best
  only in fog (6.9 cm against 23.8 cm). A general benefit of the MoE is not shown.
- **At an equal budget of 40,000 Gaussians, opacity pruning beats
  information-aware pruning** (16.75 against 16.18 dB PSNR, F-score 0.426 against
  0.329). Both clearly beat FIFO (13.24 dB). Opacity pruning loses 0.5 dB
  against the unpruned map with 3.7 times as many Gaussians.
- **Hierarchical storage alone saves little here** (6.98 against 7.33 MB of map
  on the GPU), and renders slower (32 against 4 ms), because regions have to be
  loaded. The scene is one desk; most of it is in view most of the time.
- **Static and incremental maps plan equally well**, with no collisions against
  the reference. The incremental map leaves less of the path in unseen space. No
  plan was ever blocked by a map update, so that kind of replanning is covered
  by tests only.
- Render quality is modest (17 dB on withheld frames at best).
- The information threshold never rejected a keyframe on this sequence.

Latencies are per stage, measured in two sequential passes.

<!-- generated tables: python run_slam.py report -->

## Frontend: ORB, MoE, and both

| Variant | ATE [cm] | RPE [cm/s] | RPE [°/s] | Scale factor | Tracked [%] | ORB inliers | MoE inliers | ORB [ms] | MoE [ms] | Tracking [ms] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean/orb | 5.54 | 5.52 | 3.16 | 0.644 | 100.0 | 540 | 0 | 22 | 0 | 119 |
| clean/moe | 14.71 | 5.35 | 2.55 | 0.596 | 100.0 | 0 | 438 | 0 | 39 | 127 |
| clean/orb_moe | 9.21 | 5.73 | 3.08 | 0.659 | 100.0 | 382 | 323 | 16 | 36 | 145 |
| fog/orb | 23.81 | 16.15 | 9.29 | 1.100 | 99.8 | 283 | 0 | 19 | 0 | 127 |
| fog/moe | 13.65 | 9.44 | 5.57 | 0.965 | 100.0 | 0 | 338 | 0 | 39 | 155 |
| fog/orb_moe | 6.90 | 7.24 | 4.10 | 0.972 | 100.0 | 219 | 249 | 18 | 40 | 181 |
| night/orb | 8.70 | 7.24 | 4.30 | 0.602 | 100.0 | 290 | 0 | 28 | 0 | 134 |
| night/moe | 15.42 | 8.30 | 4.18 | 0.589 | 100.0 | 0 | 346 | 0 | 44 | 175 |
| night/orb_moe | 11.27 | 8.17 | 4.56 | 0.633 | 100.0 | 209 | 235 | 28 | 45 | 204 |
| rain/orb | 4.90 | 5.98 | 3.23 | 1.044 | 100.0 | 465 | 0 | 23 | 0 | 121 |
| rain/moe | 12.78 | 9.10 | 4.99 | 0.977 | 100.0 | 0 | 367 | 0 | 42 | 155 |
| rain/orb_moe | 12.87 | 6.51 | 3.46 | 1.027 | 100.0 | 283 | 253 | 22 | 42 | 181 |
| snow/orb | 9.07 | 8.72 | 6.06 | 0.600 | 100.0 | 182 | 0 | 23 | 0 | 134 |
| snow/moe | 11.87 | 8.34 | 4.91 | 0.651 | 100.0 | 0 | 295 | 0 | 42 | 168 |
| snow/orb_moe | 13.20 | 8.79 | 5.12 | 0.669 | 100.0 | 143 | 192 | 21 | 56 | 176 |

## Mapping: storage and pruning

| Variant | PSNR [dB] | LPIPS | DSSIM | PSNR online [dB] | Accuracy [cm] | Completeness [cm] | F-score 5 cm | Gaussians | Map on GPU, mean [MB] | Map on CPU, peak [MB] | GPU peak [MB] | Process RAM [MB] | Mapping [ms/keyframe] | Render [ms] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_flat | 17.21 | 0.355 | 0.2196 | 17.15 | 3.3 | 7.9 | 0.464 | 149866 | 7.33 | 0.00 | 102 | 2328 | 740 | 3.8 |
| hierarchical | 17.22 | 0.358 | 0.2199 | 17.12 | 3.3 | 7.7 | 0.466 | 148385 | 6.98 | 7.11 | 98 | 2539 | 765 | 31.9 |
| hierarchical_fifo | 13.24 | 0.555 | 0.2929 | 16.69 | 4.8 | 15.9 | 0.289 | 39839 | 2.79 | 1.25 | 62 | 2544 | 746 | 24.3 |
| hierarchical_opacity | 16.75 | 0.356 | 0.2193 | 16.97 | 4.3 | 8.4 | 0.426 | 40000 | 2.73 | 1.83 | 61 | 2544 | 768 | 26.2 |
| hierarchical_information | 16.18 | 0.392 | 0.2355 | 17.03 | 4.4 | 12.7 | 0.329 | 39894 | 2.74 | 1.45 | 61 | 2566 | 756 | 27.2 |

## Planning: static and incremental map

| Variant | Plans | Found [%] | Replans, blocked | Replans, off path | Latency [ms] | Latency p95 [ms] | Length [m] | Clearance, own map [m] | Clearance, reference [m] | Path in collision [%] | Path in unknown space [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_map | 45 | 100 | 0 | 44 | 32 | 41 | 1.40 | 0.45 | 0.48 | 0.0 | 11.7 |
| incremental_map | 46 | 100 | 0 | 45 | 43 | 53 | 1.39 | 0.46 | 0.46 | 0.0 | 3.4 |
