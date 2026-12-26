# Results

TUM `freiburg1_desk`, 613 frames, monocular RGB, RTX 3070 Ti Laptop. All runs were computed in one session, one after
the other. [METRICS.md](METRICS.md) defines every metric.

**How to read this.** There is one run per variant on one sequence. Nothing here is statistically significant, and small
differences mean nothing. `clean` is the recorded video. Fog, night, rain and snow are **synthetic** effects rendered
onto it. ATE and RPE are errors of the online poses after similarity (scale) alignment.

## What the measurements say

**Does pruning preserve quality?**

- **Opacity pruning does, largely.** At 3.7x compression it loses 0.5 dB PSNR, SSIM stays the same, and 98.5 % of the
  measured depth is still covered. At 14.8x it loses 0.9 dB and covers 96.7 %.
- **Information-aware pruning does so only with a large budget.** At 1.9x it equals opacity pruning. At 3.7x it loses
  1.1 dB, at 7.4x 2.8 dB and at 14.9x 4.2 dB, where only 78 % of the depth is covered. It is worse than opacity pruning
  at every budget below 6.1 MB.
- FIFO loses the most at 3.7x: 3.8 dB.
- **Localization is unchanged in every case, by construction**: tracking does not use the Gaussian map. This says nothing
  about the policies.
- **Depth RMSE must be read together with its coverage.** Pruned maps have a slightly lower error (22 to 24 cm) than the
  unpruned one (25 cm), but the error counts only pixels that the map still covers.
- Hierarchical storage does not compress. Retrieving regions takes about 35 ms, and makes the backend slower
  (98 s against 82 s).

**Which features localize best?**

- **ORB alone has the lowest ATE in four of five conditions.** ORB+MoE is best only in fog (6.9 cm against 23.8 cm for
  ORB). A general benefit of the MoE is not shown.
- Tracking was lost once in all 15 runs, for a single frame: ORB in fog. It resumed.
- The reprojection error hardly differs between variants (2.7 to 3.1 px) and does not follow the ATE. It covers inliers
  only, which are limited by the 4 px threshold.

**How robust is the system?** (ORB+MoE)

- Tracking is never lost in any condition. ATE stays between 6.9 and 13.2 cm.
- Reconstruction suffers much more. Depth RMSE rises from 24 cm to between 35 and 42 cm, and PSNR falls to 10 to 11 dB
  in fog and at night. Part of that is the protocol: maps built from altered images are scored against the original ones.

**Speed**

- The whole run takes about four minutes: 142 s for the frontend, 82 to 98 s for the backend. This is an offline
  throughput of 2.6 to 2.7 frames/s, for a video of 30 frames/s. The system does not run in real time.
- Frontend times under synthetic weather include drawing the effect, so they cannot be compared with `clean`.

**Planning**

- Static and incremental maps plan equally well, without collisions against the reference. The incremental map leaves
  less of the path in unseen space. No plan was ever blocked by a map update, so that kind of replanning is covered by
  tests only.

<!-- generated tables: python run_slam.py report -->

## Frontend: ORB, MoE, and both

| Variant | ATE [cm] | RPE [cm/s] | RPE [°/s] | Reprojection RMSE [px] | Tracked [%] | Losses | Recoveries | Frontend [s] | Offline throughput [frames/s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean/orb | 5.54 | 5.52 | 3.16 | 2.99 | 100.0 | 0 | 0 | 98 | 6.29 |
| clean/moe | 14.71 | 5.35 | 2.55 | 2.70 | 100.0 | 0 | 0 | 113 | 5.43 |
| clean/orb_moe | 9.21 | 5.73 | 3.08 | 2.85 | 100.0 | 0 | 0 | 142 | 4.32 |
| fog/orb | 23.81 | 16.15 | 9.29 | 2.94 | 99.8 | 1 | 1 | 113 | 5.44 |
| fog/moe | 13.65 | 9.44 | 5.57 | 2.77 | 100.0 | 0 | 0 | 139 | 4.42 |
| fog/orb_moe | 6.90 | 7.24 | 4.10 | 2.81 | 100.0 | 0 | 0 | 155 | 3.96 |
| night/orb | 8.70 | 7.24 | 4.30 | 2.93 | 100.0 | 0 | 0 | 161 | 3.80 |
| night/moe | 15.42 | 8.30 | 4.18 | 3.09 | 100.0 | 0 | 0 | 191 | 3.22 |
| night/orb_moe | 11.27 | 8.17 | 4.56 | 2.99 | 100.0 | 0 | 0 | 212 | 2.89 |
| rain/orb | 4.90 | 5.98 | 3.23 | 3.03 | 100.0 | 0 | 0 | 111 | 5.51 |
| rain/moe | 12.78 | 9.10 | 4.99 | 2.92 | 100.0 | 0 | 0 | 136 | 4.52 |
| rain/orb_moe | 12.87 | 6.51 | 3.46 | 2.96 | 100.0 | 0 | 0 | 156 | 3.94 |
| snow/orb | 9.07 | 8.72 | 6.06 | 3.01 | 100.0 | 0 | 0 | 117 | 5.24 |
| snow/moe | 11.87 | 8.34 | 4.91 | 3.02 | 100.0 | 0 | 0 | 152 | 4.04 |
| snow/orb_moe | 13.20 | 8.79 | 5.12 | 2.96 | 100.0 | 0 | 0 | 168 | 3.65 |

## Mapping: storage and pruning

| Variant | PSNR [dB] | SSIM | LPIPS | Depth RMSE [cm] | Depth coverage [%] | F-score 5 cm | Map [MB] | Compression | Update, median [ms] | Update, p95 [ms] | Retrieval, median [ms] | Frontend [s] | Backend [s] | End to end [s] | Offline throughput [frames/s] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_flat | 17.24 | 0.560 | 0.353 | 25.0 | 99.5 | 0.466 | 11.33 | 1.0x | 630 | 739 | n/a | 142 | 82 | 224 | 2.74 |
| hierarchical | 17.17 | 0.559 | 0.356 | 24.9 | 99.5 | 0.464 | 11.37 | 1.0x | 756 | 885 | 35.0 | 142 | 98 | 240 | 2.55 |
| hierarchical_fifo | 13.40 | 0.423 | 0.553 | 22.8 | 85.2 | 0.292 | 3.04 | 3.7x | 705 | 846 | 22.7 | 142 | 90 | 232 | 2.64 |
| hierarchical_opacity | 16.75 | 0.563 | 0.360 | 22.3 | 98.5 | 0.427 | 3.05 | 3.7x | 742 | 848 | 30.5 | 142 | 94 | 236 | 2.60 |
| hierarchical_information | 16.15 | 0.529 | 0.395 | 23.7 | 93.5 | 0.335 | 3.05 | 3.7x | 730 | 836 | 26.5 | 142 | 92 | 234 | 2.62 |

## Memory budgets: what compression costs

| Variant | Map [MB] | Compression | PSNR [dB] | SSIM | LPIPS | Depth RMSE [cm] | Depth coverage [%] | ATE change [cm] | RPE change [cm/s] | PSNR change [dB] | SSIM change | LPIPS change | Depth RMSE change [cm] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unpruned | 11.33 | 1.0x | 17.24 | 0.560 | 0.353 | 25.0 | 99.5 | +0.00 | +0.00 | +0.00 | +0.000 | +0.000 | +0.0 |
| opacity/0.8MB | 0.76 | 14.8x | 16.37 | 0.556 | 0.386 | 23.0 | 96.7 | +0.00 | +0.00 | -0.87 | -0.004 | +0.033 | -2.0 |
| opacity/1.5MB | 1.53 | 7.4x | 16.53 | 0.560 | 0.366 | 22.1 | 97.9 | +0.00 | +0.00 | -0.71 | +0.000 | +0.013 | -2.9 |
| opacity/3.1MB | 3.05 | 3.7x | 16.75 | 0.563 | 0.360 | 22.3 | 98.5 | +0.00 | +0.00 | -0.49 | +0.003 | +0.007 | -2.7 |
| opacity/6.1MB | 6.10 | 1.9x | 17.01 | 0.565 | 0.347 | 23.7 | 99.4 | +0.00 | +0.00 | -0.22 | +0.005 | -0.006 | -1.3 |
| information_aware/0.8MB | 0.76 | 14.9x | 13.06 | 0.410 | 0.523 | 24.0 | 78.2 | +0.00 | +0.00 | -4.17 | -0.150 | +0.170 | -1.0 |
| information_aware/1.5MB | 1.52 | 7.4x | 14.40 | 0.471 | 0.467 | 22.2 | 85.8 | +0.00 | +0.00 | -2.84 | -0.089 | +0.114 | -2.8 |
| information_aware/3.1MB | 3.05 | 3.7x | 16.15 | 0.529 | 0.395 | 23.7 | 93.5 | +0.00 | +0.00 | -1.09 | -0.031 | +0.042 | -1.3 |
| information_aware/6.1MB | 6.09 | 1.9x | 17.03 | 0.556 | 0.358 | 24.2 | 98.6 | +0.00 | +0.00 | -0.20 | -0.004 | +0.005 | -0.8 |

## Robustness: ORB+MoE in every condition

| Variant | ATE [cm] | RPE [cm/s] | RPE [°/s] | Reprojection RMSE [px] | Tracked [%] | PSNR [dB] | SSIM | LPIPS | Depth RMSE [cm] | Depth coverage [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 9.21 | 5.73 | 3.08 | 2.85 | 100.0 | 16.15 | 0.529 | 0.395 | 23.7 | 93.5 |
| fog | 6.90 | 7.24 | 4.10 | 2.81 | 100.0 | 11.07 | 0.417 | 0.588 | 41.5 | 99.4 |
| night | 11.27 | 8.17 | 4.56 | 2.99 | 100.0 | 10.08 | 0.361 | 0.631 | 40.0 | 94.7 |
| rain | 12.87 | 6.51 | 3.46 | 2.96 | 100.0 | 15.53 | 0.461 | 0.489 | 35.1 | 95.9 |
| snow | 13.20 | 8.79 | 5.12 | 2.96 | 100.0 | 14.52 | 0.434 | 0.504 | 38.3 | 96.5 |

## Planning: static and incremental map

| Variant | Plans | Found [%] | Replans, blocked | Replans, off path | Latency [ms] | Latency p95 [ms] | Length [m] | Clearance, own map [m] | Clearance, reference [m] | Path in collision [%] | Path in unknown space [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static_map | 45 | 100 | 0 | 44 | 26 | 30 | 1.40 | 0.45 | 0.48 | 0.0 | 11.7 |
| incremental_map | 46 | 100 | 0 | 45 | 32 | 42 | 1.39 | 0.46 | 0.46 | 0.0 | 3.4 |
