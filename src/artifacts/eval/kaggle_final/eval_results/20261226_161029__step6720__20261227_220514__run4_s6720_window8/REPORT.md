# Evaluation report - `20261226_161029__step6720__20261227_220514__run4_s6720_window8`

- checkpoint: `/kaggle/input/notebooks/kushhhhhh16/glacier-train-run4/runs/20261226_161029/ckpt_latest.pt` (step 6720, epoch 19)
- backbone evaluated: `student` | split: `test` | glaciers: 370 | timestamps: 2960
- config + seed + git state: see `run_manifest.json`
- every number below is also in `summary.json`; per-test details are in the sub-folders

## Test 1 - Head 2 (temporal distance)

Held-out glaciers: **366**, pairs: **6893**. Predictions use the **student** backbone + trained Head 2 (the path it was trained on). Errors in years; CIs resample glaciers.

**MAE 0.424 yr** (95% CI 0.419-0.429), RMSE 0.505 yr, Spearman 0.061.

### Per gap range
| gap_range_yr | n_pairs | mae_yr | bias_yr |
|---|---|---|---|
| <0.5 | 2509 | 0.6181 | 0.6181 |
| 0.5-1 | 2633 | 0.2037 | 0.1824 |
| 1-2 | 1751 | 0.4768 | -0.4209 |
| 2-4 | 0 | nan | nan |
| >=4 | 0 | nan | nan |

### Head 2 vs controls (head2_archi.md section 8)
| predictor | features | n_pairs | MAE_yr | MAE_95CI | RMSE_yr | Spearman |
|---|---|---|---|---|---|---|
| Head 2 (trained, student) | time-blind TET (firewall) | 6893 | 0.4239 | [0.419, 0.429] | 0.5048 | 0.0611 |
| metadata: train-mean gap | metadata only (no images, no true gap) | 6893 | 0.3717 | [0.369, 0.374] | 0.4493 | nan |
| metadata: train-median gap | metadata only (no images, no true gap) | 6893 | 0.3664 | [0.363, 0.369] | 0.4522 | nan |
| metadata: linear(index diff, length, season diff) | metadata only (no images, no true gap) | 6893 | 0.0947 | [0.093, 0.096] | 0.1146 | 0.9579 |
| metadata: boosted trees(index diff, length, season diff) | metadata only (no images, no true gap) | 6893 | 0.0943 | [0.093, 0.096] | 0.1141 | 0.9579 |
| ridge probe [student] timestamp_out | post-TET (dates visible to TET) | 6893 | 0.3506 | [0.345, 0.355] | 0.4400 | 0.2646 |
| ridge probe [student] timestamp_out_blind | post-TET, time-blind (firewall) | 6893 | 0.3539 | [0.350, 0.357] | 0.4392 | 0.2258 |
| ridge probe [student] visual_pool | pre-TET appearance only | 6893 | 0.3562 | [0.353, 0.359] | 0.4455 | 0.1725 |
| ridge probe [random] timestamp_out | post-TET (dates visible to TET) | 6893 | 0.0717 | [0.069, 0.074] | 0.0959 | 0.9764 |
| ridge probe [random] timestamp_out_blind | post-TET, time-blind (firewall) | 6893 | 0.3542 | [0.350, 0.357] | 0.4432 | 0.2013 |
| ridge probe [random] visual_pool | pre-TET appearance only | 6893 | 0.3580 | [0.355, 0.361] | 0.4465 | 0.1669 |
| ridge probe [pretrained] timestamp_out | post-TET (dates visible to TET) | 6893 | 0.0295 | [0.028, 0.031] | 0.0385 | 0.9958 |
| ridge probe [pretrained] timestamp_out_blind | post-TET, time-blind (firewall) | 6893 | 0.3524 | [0.349, 0.356] | 0.4409 | 0.2277 |
| ridge probe [pretrained] visual_pool | pre-TET appearance only | 6893 | 0.3553 | [0.352, 0.358] | 0.4446 | 0.1844 |

Pair-order invariance (Experiment G): max |pred(i,j) - pred(j,i)| = 2.38e-07 (should be ~0).

**How to read this.** Head 2 only shows learned *visual* temporal distance if it beats the metadata-only rows (which see index difference / length / season, never images) AND the pre-TET appearance probe is clearly better than the same probe on random weights. If the metadata rows win, the pair construction is making the task trivially easy; if the post-TET probe is strong but the pre-TET one is weak, the score comes mainly from the explicit date encoding in the TET. Either outcome is reportable; neither supports a claim that Head 2 measures glacier change.

![](head2/fig_calibration_error_head2.png)
![](head2/fig_gap_distribution_head2.png)

## Test 2 - Embedding analysis

2364 usable held-out timestamps from 369 glaciers; `student` backbone vs an untrained `random`, `pretrained` baseline(s) of the same architecture.

### Embedding health (collapse check)
| model | variance | effective_rank | mean_pairwise_cos | dim |
|---|---|---|---|---|
| student | 0.4857 | 16.5165 | 0.3718 | 768 |
| random | 0.1527 | 54.9228 | 0.8377 | 768 |
| pretrained | 0.0214 | 26.7755 | 0.9783 | 768 |

### Share of variance explained by each factor (eta-squared)
Rows marked `| within glacier` first subtract each glacier's mean embedding, so they show what the embedding encodes *about change over time* rather than which glacier it is.
| model | glacier identity | season | year | season | within glacier | year | within glacier |
|---|---|---|---|---|---|
| student | 0.2407 | 0.3823 | 0.0010 | 0.4534 | 0.0013 |
| random | 0.4566 | 0.1706 | 0.0467 | 0.2748 | 0.0746 |
| pretrained | 0.2944 | 0.2204 | 0.3023 | 0.2893 | 0.3761 |

### Linear probes (5-fold CV, whole glaciers held out)
| model | target | acc | balanced_acc | majority_chance | classes | n |
|---|---|---|---|---|---|---|
| student | season (4) | 0.8515 | 0.8552 | 0.2893 | 4 | 2364 |
| student | geographic cluster (6) | 0.7327 | 0.7464 | 0.3519 | 6 | 2364 |
| student | glacier size (area terciles) | 0.4065 | 0.4061 | 0.3426 | 3 | 2364 |
| student | latitude (terciles) | 0.7153 | 0.7153 | 0.3841 | 3 | 2364 |
| student | year | 0.9310 | 0.9295 | 0.5470 | 2 | 2364 |
| random | season (4) | 0.9992 | 0.9992 | 0.2893 | 4 | 2364 |
| random | geographic cluster (6) | 0.7657 | 0.7899 | 0.3519 | 6 | 2364 |
| random | glacier size (area terciles) | 0.4475 | 0.4477 | 0.3426 | 3 | 2364 |
| random | latitude (terciles) | 0.7377 | 0.7384 | 0.3841 | 3 | 2364 |
| random | year | 1.0000 | 1.0000 | 0.5470 | 2 | 2364 |
| pretrained | season (4) | 1.0000 | 1.0000 | 0.2893 | 4 | 2364 |
| pretrained | geographic cluster (6) | 0.7593 | 0.7735 | 0.3519 | 6 | 2364 |
| pretrained | glacier size (area terciles) | 0.4598 | 0.4614 | 0.3426 | 3 | 2364 |
| pretrained | latitude (terciles) | 0.7191 | 0.7184 | 0.3841 | 3 | 2364 |
| pretrained | year | 1.0000 | 1.0000 | 0.5470 | 2 | 2364 |

Geographic clusters are k-means groups of glacier centroids 46N,8E (n=128), 41N,73E (n=68), 43N,43E (n=49), 60N,7E (n=27), 47N,11E (n=78), 35N,73E (n=20). The manifest's `region` field holds glacier names rather than regions, so it cannot be probed.

A probe only supports 'the representation organises by X' when it clearly beats both `majority_chance` and the untrained baseline. Region/latitude/size accuracy can reflect glacier identity leaking through spectral appearance, since glaciers in one region look alike.

![](embeddings/fig_tsne.png)

## Test 3 - Temporal trajectories

347 held-out glaciers with >= 4 usable timestamps; means over glaciers with bootstrap 95% CIs (resampling glaciers).

| model | n_glaciers | path_ratio | path_ratio_95CI | spearman_gap_all | spearman_gap_all_95CI | spearman_gap_same_season | spearman_gap_same_season_95CI | spearman_pixel_same_season | spearman_pixel_same_season_95CI | partial_pixel_given_gap | partial_pixel_given_gap_95CI | seasonal_over_annual | seasonal_over_annual_95CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| student | 347 | 1.0530 | [1.035, 1.072] | -0.0834 | [-0.107, -0.059] | -0.0993 | [-0.210, 0.012] | 0.7241 | [0.659, 0.781] | nan | [nan, nan] | 6.7109 | [5.059, 8.716] |
| random | 347 | 0.9543 | [0.937, 0.974] | 0.1347 | [0.110, 0.157] | 0.0345 | [-0.075, 0.137] | 0.8052 | [0.760, 0.845] | nan | [nan, nan] | 2.0597 | [1.919, 2.209] |
| pretrained | 347 | 0.5508 | [0.538, 0.565] | 0.7932 | [0.774, 0.811] | 0.4734 | [0.380, 0.564] | 0.4293 | [0.338, 0.516] | nan | [nan, nan] | 0.6955 | [0.668, 0.724] |

- `path_ratio` < 1: the true chronological order is smoother than random order.
- `spearman_gap_*`: does embedding distance grow with elapsed time (all pairs / same-season pairs only)?
- `spearman_pixel_same_season` and `partial_pixel_given_gap`: does embedding distance track pixel-space change between same-season dates, and does it still do so once elapsed time is regressed out?
- `seasonal_over_annual` > 1: seasons differ more than the same season does year-on-year, i.e. the seasonal cycle dominates the embedding.

Mean pixel-change-vs-gap (same season) is -0.04: if this is near zero the pixel proxy mostly measures noise, and the embedding-vs-pixel correlations should be read accordingly.

**Caveat.** Pixel change is a proxy, not a retreat measurement. A positive correlation means the embedding moves when the scene looks different; it does not show that it encodes glacier retreat specifically.

![](trajectories/fig_examples.png)
![](trajectories/fig_summary.png)

## Test 4 - Retrieval

2364 usable held-out timestamps from 369 glaciers; every timestamp is a query against all others.

### Task A - glacier-identity retrieval (all test timestamps as the pool)
| representation | P@1 | P@5 | mAP | chance_P@1 | n_queries |
|---|---|---|---|---|---|
| student | 0.0644 | 0.0276 | 0.0239 | 0.0025 | 2361 |
| random | 0.1084 | 0.0533 | 0.0487 | 0.0025 | 2361 |
| pretrained | 0.0834 | 0.0346 | 0.0306 | 0.0025 | 2361 |
| raw pixels (32x32) | 0.7798 | 0.4205 | 0.3826 | 0.0025 | 2361 |

### Task B - similar state within a glacier (candidates = same glacier only)
| representation | top1_same_season | chance_same_season | hit@1_same_season_adjacent_year | chance_adjacent_year | median_top1_time_offset_yr | mean_candidate_time_offset_yr | n_queries |
|---|---|---|---|---|---|---|---|
| student | 0.5013 | 0.1442 | 0.5888 | 0.1694 | 0.9418 | 0.7316 | 2314 |
| random | 0.2826 | 0.1442 | 0.3320 | 0.1694 | 0.5065 | 0.7316 | 2314 |
| pretrained | 0.0281 | 0.1442 | 0.0330 | 0.1694 | 0.2272 | 0.7316 | 2314 |
| raw pixels (32x32) | 0.4901 | 0.1442 | 0.5756 | 0.1694 | 0.9418 | 0.7316 | 2314 |

Read each row against its chance column. Raw pixels are a legitimate baseline: if they match or beat the trained model on a task, that task does not demonstrate the benefit of pretraining. Identity retrieval measures appearance, so it is not evidence about temporal reasoning; Task B is the more relevant one.

![](retrieval/fig_neighbours.png)

## Test 5 - Robustness

Embedding drift uses the `student` backbone; Head 2 error uses the student path it was trained on. Means over glaciers with bootstrap 95% CIs.

### A. Missing observations (random drop, 3 repeats per glacier)
| condition | n_glaciers | drift | drift_95CI | seq_drift | seq_drift_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| dropped 0% (full) | 370 | 0.0000 | [0.000, 0.000] | 0.0000 | [0.000, 0.000] | 0.4284 | [0.420, 0.437] |
| dropped 10% | 370 | 0.0018 | [0.002, 0.002] | 0.0020 | [0.002, 0.002] | 0.4279 | [0.419, 0.437] |
| dropped 25% | 370 | 0.0044 | [0.004, 0.005] | 0.0045 | [0.004, 0.005] | 0.4314 | [0.422, 0.441] |
| dropped 50% | 370 | 0.0161 | [0.015, 0.017] | 0.0127 | [0.012, 0.013] | 0.4267 | [0.415, 0.438] |
| dropped 75% | 370 | 0.0436 | [0.041, 0.046] | 0.0260 | [0.025, 0.027] | 0.4586 | [0.436, 0.480] |

### B. Short sequences (first / last L timestamps)
| condition | n_glaciers | drift | drift_95CI | seq_drift | seq_drift_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| L=2 | 370 | 0.0563 | [0.054, 0.059] | 0.0296 | [0.028, 0.031] | 0.7039 | [0.687, 0.721] |
| L=3 | 370 | 0.0243 | [0.023, 0.025] | 0.0183 | [0.017, 0.019] | 0.5474 | [0.533, 0.563] |
| L=4 | 370 | 0.0200 | [0.019, 0.021] | 0.0159 | [0.015, 0.017] | 0.4716 | [0.457, 0.487] |
| L=6 | 370 | 0.0121 | [0.011, 0.013] | 0.0108 | [0.010, 0.011] | 0.4414 | [0.431, 0.452] |
| L=8 | 370 | 0.0000 | [0.000, 0.000] | 0.0000 | [0.000, 0.000] | 0.4284 | [0.420, 0.437] |

Sequence-level re-identification between two non-overlapping windows of one glacier:
| window_length | n_glaciers | top1_reidentification | chance |
|---|---|---|---|
| 2 | 370 | 0.0108 | 0.0027 |
| 3 | 370 | 0.0135 | 0.0027 |
| 4 | 370 | 0.0297 | 0.0027 |

### C. Observed cloud cover
| cloud_pct_bin | n_timestamps | mean_dist_to_glacier_centroid | head2_MAE_yr_(pair max cloud) | n_pairs |
|---|---|---|---|---|
| <5% | 1923 | 0.3002 | 0.4168 | 4695 |
| 5-20% | 441 | 0.3430 | 0.4392 | 2198 |
| 20-50% | 0 | nan | nan | 0 |
| >=50% | 0 | nan | nan | 0 |

### D. Simulated cloud occlusion
| condition | n_glaciers | drift | drift_95CI | usable_fraction | usable_fraction_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| 10% of each image occluded | 24 | 0.0022 | [0.001, 0.004] | 0.8073 | [0.734, 0.875] | 0.4389 | [0.412, 0.470] |
| 25% of each image occluded | 24 | 0.0063 | [0.005, 0.008] | 0.7812 | [0.703, 0.859] | 0.4454 | [0.410, 0.488] |
| 50% of each image occluded | 24 | 0.0206 | [0.017, 0.025] | 0.5625 | [0.437, 0.672] | 0.4180 | [0.390, 0.447] |

**How to read this.** Drift measures how much context matters, not whether the output is wrong; the task-facing numbers are Head 2 MAE and re-identification. A flat Head 2 MAE as timestamps are removed supports the variable-length claim; a sharp rise at small L or high drop rates shows where the model needs context. The observed-cloud bins confound cloud with season (winter scenes are cloudier), so prefer the simulated occlusion for a controlled statement.

![](robustness/fig_missing_and_length.png)
![](robustness/fig_clouds.png)
