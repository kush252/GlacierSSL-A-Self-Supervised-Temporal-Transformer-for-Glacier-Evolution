# Evaluation report - `glacier-ssl-checkpoints-non-collapse-actual__step6720__20261110_172719__window8`

- checkpoint: `/kaggle/input/datasets/thorfromasgard/glacier-ssl-checkpoints-non-collapse-actual/ckpt_latest.pt` (step 6720, epoch 19)
- backbone evaluated: `student` | split: `test` | glaciers: 370 | timestamps: 2960
- config + seed + git state: see `run_manifest.json`
- every number below is also in `summary.json`; per-test details are in the sub-folders

## Test 1 - Head 2 (temporal distance)

Held-out glaciers: **366**, pairs: **6893**. Predictions use the **student** backbone + trained Head 2 (the path it was trained on). Errors in years; CIs resample glaciers.

**MAE 0.368 yr** (95% CI 0.365-0.372), RMSE 0.466 yr, Spearman 0.074.

### Per gap range
| gap_range_yr | n_pairs | mae_yr | bias_yr |
|---|---|---|---|
| <0.5 | 2509 | 0.3206 | 0.3206 |
| 0.5-1 | 2633 | 0.1665 | -0.1394 |
| 1-2 | 1751 | 0.7407 | -0.7407 |
| 2-4 | 0 | nan | nan |
| >=4 | 0 | nan | nan |

### Head 2 vs controls (head2_archi.md section 8)
| predictor | features | n_pairs | MAE_yr | MAE_95CI | RMSE_yr | Spearman |
|---|---|---|---|---|---|---|
| Head 2 (trained, student) | post-TET timestamp_out | 6893 | 0.3685 | [0.365, 0.372] | 0.4655 | 0.0738 |
| metadata: train-mean gap | metadata only (no images, no true gap) | 6893 | 0.3717 | [0.369, 0.374] | 0.4493 | nan |
| metadata: train-median gap | metadata only (no images, no true gap) | 6893 | 0.3664 | [0.363, 0.369] | 0.4522 | nan |
| metadata: linear(index diff, length, season diff) | metadata only (no images, no true gap) | 6893 | 0.0947 | [0.093, 0.096] | 0.1146 | 0.9579 |
| metadata: boosted trees(index diff, length, season diff) | metadata only (no images, no true gap) | 6893 | 0.0943 | [0.093, 0.096] | 0.1141 | 0.9579 |
| ridge probe [student] timestamp_out | post-TET (dates visible to TET) | 6893 | 0.3574 | [0.354, 0.360] | 0.4475 | 0.1434 |
| ridge probe [student] visual_pool | pre-TET appearance only | 6893 | 0.3602 | [0.357, 0.363] | 0.4505 | 0.1052 |
| ridge probe [random] timestamp_out | post-TET (dates visible to TET) | 6893 | 0.0606 | [0.058, 0.063] | 0.0817 | 0.9818 |
| ridge probe [random] visual_pool | pre-TET appearance only | 6893 | 0.3572 | [0.354, 0.360] | 0.4471 | 0.1642 |

Pair-order invariance (Experiment G): max |pred(i,j) - pred(j,i)| = 1.19e-07 (should be ~0).

**How to read this.** Head 2 only shows learned *visual* temporal distance if it beats the metadata-only rows (which see index difference / length / season, never images) AND the pre-TET appearance probe is clearly better than the same probe on random weights. If the metadata rows win, the pair construction is making the task trivially easy; if the post-TET probe is strong but the pre-TET one is weak, the score comes mainly from the explicit date encoding in the TET. Either outcome is reportable; neither supports a claim that Head 2 measures glacier change.

![](head2/fig_calibration_error_head2.png)
![](head2/fig_gap_distribution_head2.png)

## Test 2 - Embedding analysis

2364 usable held-out timestamps from 369 glaciers; `student` backbone vs an untrained `random` baseline(s) of the same architecture.

### Embedding health (collapse check)
| model | variance | effective_rank | mean_pairwise_cos | dim |
|---|---|---|---|---|
| student | 0.1521 | 15.5105 | 0.7570 | 768 |
| random | 0.1317 | 48.5090 | 0.8599 | 768 |

### Share of variance explained by each factor (eta-squared)
Rows marked `| within glacier` first subtract each glacier's mean embedding, so they show what the embedding encodes *about change over time* rather than which glacier it is.
| model | glacier identity | season | year | season | within glacier | year | within glacier |
|---|---|---|---|---|---|
| student | 0.2452 | 0.3911 | 0.0013 | 0.4759 | 0.0013 |
| random | 0.4633 | 0.1804 | 0.0554 | 0.2973 | 0.0896 |

### Linear probes (5-fold CV, whole glaciers held out)
| model | target | acc | balanced_acc | majority_chance | classes | n |
|---|---|---|---|---|---|---|
| student | season (4) | 0.6992 | 0.7079 | 0.2893 | 4 | 2364 |
| student | geographic cluster (6) | 0.5939 | 0.5632 | 0.3519 | 6 | 2364 |
| student | glacier size (area terciles) | 0.4107 | 0.4104 | 0.3426 | 3 | 2364 |
| student | latitude (terciles) | 0.6277 | 0.6216 | 0.3841 | 3 | 2364 |
| student | year | 0.8532 | 0.8513 | 0.5470 | 2 | 2364 |
| random | season (4) | 0.9992 | 0.9992 | 0.2893 | 4 | 2364 |
| random | geographic cluster (6) | 0.7640 | 0.7792 | 0.3519 | 6 | 2364 |
| random | glacier size (area terciles) | 0.4412 | 0.4415 | 0.3426 | 3 | 2364 |
| random | latitude (terciles) | 0.7225 | 0.7233 | 0.3841 | 3 | 2364 |
| random | year | 1.0000 | 1.0000 | 0.5470 | 2 | 2364 |

Geographic clusters are k-means groups of glacier centroids 46N,8E (n=128), 41N,73E (n=68), 43N,43E (n=49), 60N,7E (n=27), 47N,11E (n=78), 35N,73E (n=20). The manifest's `region` field holds glacier names rather than regions, so it cannot be probed.

A probe only supports 'the representation organises by X' when it clearly beats both `majority_chance` and the untrained baseline. Region/latitude/size accuracy can reflect glacier identity leaking through spectral appearance, since glaciers in one region look alike.

![](embeddings/fig_tsne.png)

## Test 3 - Temporal trajectories

347 held-out glaciers with >= 4 usable timestamps; means over glaciers with bootstrap 95% CIs (resampling glaciers).

| model | n_glaciers | path_ratio | path_ratio_95CI | spearman_gap_all | spearman_gap_all_95CI | spearman_gap_same_season | spearman_gap_same_season_95CI | spearman_pixel_same_season | spearman_pixel_same_season_95CI | partial_pixel_given_gap | partial_pixel_given_gap_95CI | seasonal_over_annual | seasonal_over_annual_95CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| student | 347 | 1.0494 | [1.027, 1.073] | -0.0758 | [-0.099, -0.052] | -0.0892 | [-0.187, 0.007] | 0.6224 | [0.533, 0.697] | nan | [nan, nan] | 9.6019 | [6.537, 13.708] |
| random | 347 | 0.9232 | [0.904, 0.944] | 0.1813 | [0.155, 0.206] | 0.0374 | [-0.086, 0.145] | 0.8138 | [0.762, 0.860] | nan | [nan, nan] | 1.9518 | [1.822, 2.087] |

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
| student | 0.2105 | 0.0795 | 0.0670 | 0.0025 | 2361 |
| random | 0.1182 | 0.0581 | 0.0525 | 0.0025 | 2361 |
| raw pixels (32x32) | 0.8056 | 0.4647 | 0.4295 | 0.0025 | 2361 |

### Task B - similar state within a glacier (candidates = same glacier only)
| representation | top1_same_season | chance_same_season | hit@1_same_season_adjacent_year | chance_adjacent_year | median_top1_time_offset_yr | mean_candidate_time_offset_yr | n_queries |
|---|---|---|---|---|---|---|---|
| student | 0.3989 | 0.1442 | 0.4685 | 0.1694 | 0.8953 | 0.7316 | 2314 |
| random | 0.2519 | 0.1442 | 0.2959 | 0.1694 | 0.4244 | 0.7316 | 2314 |
| raw pixels (32x32) | 0.4888 | 0.1442 | 0.5741 | 0.1694 | 0.9418 | 0.7316 | 2314 |

Read each row against its chance column. Raw pixels are a legitimate baseline: if they match or beat the trained model on a task, that task does not demonstrate the benefit of pretraining. Identity retrieval measures appearance, so it is not evidence about temporal reasoning; Task B is the more relevant one.

![](retrieval/fig_neighbours.png)

## Test 5 - Robustness

Embedding drift uses the `student` backbone; Head 2 error uses the student path it was trained on. Means over glaciers with bootstrap 95% CIs.

### A. Missing observations (random drop, 3 repeats per glacier)
| condition | n_glaciers | drift | drift_95CI | seq_drift | seq_drift_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| dropped 0% (full) | 370 | 0.0000 | [0.000, 0.000] | 0.0000 | [0.000, 0.000] | 0.3622 | [0.355, 0.369] |
| dropped 10% | 370 | 0.0020 | [0.002, 0.002] | 0.0009 | [0.001, 0.001] | 0.3619 | [0.354, 0.369] |
| dropped 25% | 370 | 0.0050 | [0.004, 0.006] | 0.0024 | [0.002, 0.003] | 0.3636 | [0.355, 0.372] |
| dropped 50% | 370 | 0.0236 | [0.022, 0.026] | 0.0150 | [0.014, 0.016] | 0.3543 | [0.342, 0.366] |
| dropped 75% | 370 | 0.2404 | [0.223, 0.259] | 0.2088 | [0.193, 0.224] | 0.2996 | [0.275, 0.327] |

### B. Short sequences (first / last L timestamps)
| condition | n_glaciers | drift | drift_95CI | seq_drift | seq_drift_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| L=2 | 370 | 0.6625 | [0.647, 0.678] | 0.5758 | [0.562, 0.589] | 0.0499 | [0.047, 0.053] |
| L=3 | 370 | 0.1468 | [0.139, 0.155] | 0.1573 | [0.150, 0.164] | 0.1300 | [0.126, 0.135] |
| L=4 | 370 | 0.0496 | [0.048, 0.052] | 0.0566 | [0.054, 0.059] | 0.2014 | [0.197, 0.206] |
| L=6 | 370 | 0.0088 | [0.008, 0.010] | 0.0074 | [0.007, 0.008] | 0.2868 | [0.281, 0.292] |
| L=8 | 370 | 0.0000 | [0.000, 0.000] | 0.0000 | [0.000, 0.000] | 0.3622 | [0.355, 0.369] |

Sequence-level re-identification between two non-overlapping windows of one glacier:
| window_length | n_glaciers | top1_reidentification | chance |
|---|---|---|---|
| 2 | 370 | 0.0162 | 0.0027 |
| 3 | 370 | 0.0108 | 0.0027 |
| 4 | 370 | 0.0162 | 0.0027 |

### C. Observed cloud cover
| cloud_pct_bin | n_timestamps | mean_dist_to_glacier_centroid | head2_MAE_yr_(pair max cloud) | n_pairs |
|---|---|---|---|---|
| <5% | 1923 | 0.1108 | 0.3611 | 4695 |
| 5-20% | 441 | 0.1236 | 0.3842 | 2198 |
| 20-50% | 0 | nan | nan | 0 |
| >=50% | 0 | nan | nan | 0 |

### D. Simulated cloud occlusion
| condition | n_glaciers | drift | drift_95CI | usable_fraction | usable_fraction_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| 10% of each image occluded | 24 | 0.0030 | [0.002, 0.004] | 0.8073 | [0.734, 0.875] | 0.3769 | [0.348, 0.407] |
| 25% of each image occluded | 24 | 0.0102 | [0.008, 0.013] | 0.7812 | [0.703, 0.859] | 0.3918 | [0.348, 0.446] |
| 50% of each image occluded | 24 | 0.0334 | [0.027, 0.042] | 0.5625 | [0.437, 0.672] | 0.3630 | [0.324, 0.403] |

**How to read this.** Drift measures how much context matters, not whether the output is wrong; the task-facing numbers are Head 2 MAE and re-identification. A flat Head 2 MAE as timestamps are removed supports the variable-length claim; a sharp rise at small L or high drop rates shows where the model needs context. The observed-cloud bins confound cloud with season (winter scenes are cloudier), so prefer the simulated occlusion for a controlled statement.

![](robustness/fig_missing_and_length.png)
![](robustness/fig_clouds.png)
