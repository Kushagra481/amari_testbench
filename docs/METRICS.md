# Metrics

What is measured, how, and what is not available. Values are in [RESULTS.md](RESULTS.md). Metric names end in their
unit, and are the same in `evaluation.json`, the suite tables and MLflow.

Ground truth and sensor depth are read by the evaluation only, after both passes. Changing or deleting them does not
change a single pose or Gaussian; a test checks that. The one other use of sensor depth is to draw synthetic
fog onto the input images.

## Localization and tracking

| Metric | Name | Definition |
| --- | --- | --- |
| ATE | `trajectory/ate_rmse_m` | RMSE of the camera position after similarity alignment, because one camera cannot measure scale. Computed with evo |
| RPE | `trajectory/rpe_translation_m`, `rpe_rotation_deg` | RMSE of the motion error over 30 frames (one second), all pairs |
| Reprojection error | `reprojection/rmse_px`, `mean_px`, `median_px`, `p95_px` | Distance between features and their projected landmarks, for the inliers of each pose |
| Success rate | `tracking/tracked_fraction` | Share of frames whose pose rests on measurements |
| Losses | `tracking/losses` | Uninterrupted series of frames whose pose was only predicted |
| Recoveries | `tracking/recoveries` | Losses after which tracking resumed |

- The reprojection error of inliers is limited by the inlier threshold. It shows precision, not whether tracking failed.
- There is no relocalization. A recovery means that tracking continued from the predicted pose.

## Reconstruction

Every tenth frame is kept out of the map and used for scoring. Images and depth are scored separately.

| Metric | Name | Definition |
| --- | --- | --- |
| PSNR, SSIM, LPIPS | `rendering/psnr_db`, `ssim`, `lpips` | Render against the recorded image without weather, at 320 x 240 |
| Depth RMSE | `depth/rmse_m` | Rendered depth against the depth sensor, between 0.3 and 4 m |
| Depth coverage | `depth/coverage` | Share of the sensor pixels that the map covers; only those enter the RMSE |
| Geometry | `geometry/...` | Distances between Gaussian centres and the reference surface |

- Without suffix: mean over the withheld frames, rendered from the final map. `_online`: rendered right after each frame
  arrived. `_median`, `_p10` and `_p90`: median, and the limit of the worst tenth.
- Depth uses the one scale factor of the trajectory. Fitting a scale per image would hide errors.

## Memory efficiency

| Metric | Name | Definition |
| --- | --- | --- |
| Memory consumption | `memory/map_final_mb`, `map_peak_mb` | Bytes of all stored Gaussian attributes and bookkeeping, wherever they are kept |
| Compression ratio | `memory/compression_ratio` | Size of the unpruned flat map divided by the size of this map, both after the last frame |
| Update latency | `memory/map_update_{mean,median,p95}_ms` | Integrating one keyframe: retrieval, new Gaussians, optimization, pruning |
| Retrieval latency | `memory/map_retrieval_{mean,median,p95}_ms` | Selecting the regions a view needs and moving them between CPU and GPU. Not applicable to flat storage |
| Cost of compression | `degradation/..._change` | This run minus the unpruned run: ATE, RPE, PSNR, SSIM, LPIPS, depth RMSE |

- **The change of ATE and RPE is zero by construction.** Tracking runs in the first pass and does not use the Gaussian
  map, so pruning cannot affect it. It is not a finding about a pruning policy.
- Compression and its cost need the unpruned run of the same input: `run_slam.py suite mapping` computes it for the
  original images. Otherwise these metrics are left out.

## Computational performance

`performance/frontend_time_s`, `backend_time_s`, `end_to_end_time_s` and the matching `..._offline_fps`.

- The passes run one after the other, so end to end is their sum. Loading the networks, evaluation, MLflow and the
  viewer are not included.
- Under synthetic weather, the frontend time includes drawing the effect onto the images.
- Throughput is **offline processing throughput**: frames divided by computing time. The system does not run in real
  time, and its passes do not run at the same time.

## Environmental conditions

| Condition | Source |
| --- | --- |
| Normal illumination (`clean`) | **Real**: the recorded images |
| Low illumination (`night`), `rain`, `snow`, `fog` | **Synthetic**: effects rendered onto the recorded images |

Reconstructions are always scored against the recorded image without the effect. A map built from foggy images therefore
scores low even where it reproduces its input well.

## Not available

| Metric | Reason |
| --- | --- |
| Motion blur as a condition | No such effect is implemented. The recording contains some natural blur, but it is not labelled |
| Recovery by relocalization | Not implemented |
| Effect of the map on localization | The map does not feed back into tracking |
| Compression over time in bad weather | No unpruned run is computed for those inputs |
| Performance in real rain, snow, fog or night | The dataset has none |
| Statistical significance | One run per variant, on one sequence |

Not reported on purpose: numbers of Gaussians, information metrics, and use of CPU, GPU, RAM and VRAM. The information
analysis still decides whether a keyframe may extend the map, and the memory limits still protect the computer.

## In MLflow

| Where | What |
| --- | --- |
| Metrics as named above | One value per run |
| `per_frame/...` | One value per frame: position error, drift, reprojection error, tracking, image and depth scores, map size, compression, latencies |
| `statistics/..._mean`, `_median`, `_p95` | Of every per-frame series |
| `vs_baseline/...` | Difference from the suite's baseline, which the tag `baseline` names |
| Tags `input`, `condition` | Whether the images are recorded or have synthetic weather |

Runs with the tag `layout` = 3 use these names. Runs tracked by older versions stay in the database unchanged.
