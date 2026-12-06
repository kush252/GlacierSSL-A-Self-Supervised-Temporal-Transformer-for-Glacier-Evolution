# Evaluation report - `glacier-ssl-checkpoints-non-collapse-actual__step6720__20261110_163539__full36`

- checkpoint: `/kaggle/input/datasets/thorfromasgard/glacier-ssl-checkpoints-non-collapse-actual/ckpt_latest.pt` (step 6720, epoch 19)
- backbone evaluated: `student` | split: `test` | glaciers: 370 | timestamps: 13320
- config + seed + git state: see `run_manifest.json`
- every number below is also in `summary.json`; per-test details are in the sub-folders

## Test 1 - Head 2 (temporal distance)

Held-out glaciers: **369**, pairs: **142557**. Predictions use the **student** backbone + trained Head 2 (the path it was trained on). Errors in years; CIs resample glaciers.

**MAE 2.609 yr** (95% CI 2.595-2.623), RMSE 3.267 yr, Spearman 0.475.

### Per gap range
| gap_range_yr | n_pairs | mae_yr | bias_yr |
|---|---|---|---|
| <0.5 | 11976 | 0.1048 | 0.0226 |
| 0.5-1 | 15568 | 0.4291 | -0.4285 |
| 1-2 | 27905 | 1.1428 | -1.1428 |
| 2-4 | 43928 | 2.5345 | -2.5345 |
| >=4 | 43180 | 5.1123 | -5.1123 |

### Head 2 vs controls (head2_archi.md section 8)
| predictor | features | n_pairs | MAE_yr | MAE_95CI | RMSE_yr | Spearman |
|---|---|---|---|---|---|---|
| Head 2 (trained, student) | post-TET timestamp_out | 142557 | 2.6088 | [2.595, 2.623] | 3.2673 | 0.4754 |
| metadata: train-mean gap | metadata only (no images, no true gap) | 142557 | 1.7204 | [1.714, 1.727] | 2.0427 | nan |
| metadata: train-median gap | metadata only (no images, no true gap) | 142557 | 1.6877 | [1.680, 1.696] | 2.0562 | nan |
| metadata: linear(index diff, length, season diff) | metadata only (no images, no true gap) | 142557 | 0.0855 | [0.085, 0.086] | 0.1046 | 0.9983 |
| metadata: boosted trees(index diff, length, season diff) | metadata only (no images, no true gap) | 142557 | 0.0854 | [0.085, 0.086] | 0.1046 | 0.9983 |
| ridge probe [student] timestamp_out | post-TET (dates visible to TET) | 142557 | 1.0096 | [0.996, 1.024] | 1.3054 | 0.7322 |
| ridge probe [student] visual_pool | pre-TET appearance only | 142557 | 1.4128 | [1.401, 1.425] | 1.7892 | 0.5148 |
| ridge probe [random] timestamp_out | post-TET (dates visible to TET) | 142557 | 0.1586 | [0.156, 0.162] | 0.2172 | 0.9961 |
| ridge probe [random] visual_pool | pre-TET appearance only | 142557 | 1.3873 | [1.375, 1.400] | 1.7592 | 0.5408 |

Pair-order invariance (Experiment G): max |pred(i,j) - pred(j,i)| = 1.79e-07 (should be ~0).

**How to read this.** Head 2 only shows learned *visual* temporal distance if it beats the metadata-only rows (which see index difference / length / season, never images) AND the pre-TET appearance probe is clearly better than the same probe on random weights. If the metadata rows win, the pair construction is making the task trivially easy; if the post-TET probe is strong but the pre-TET one is weak, the score comes mainly from the explicit date encoding in the TET. Either outcome is reportable; neither supports a claim that Head 2 measures glacier change.

![](head2/fig_calibration_error_head2.png)
![](head2/fig_gap_distribution_head2.png)

## Test 2 - Embedding analysis

12135 usable held-out timestamps from 369 glaciers; `student` backbone vs an untrained `random` baseline(s) of the same architecture.

### Embedding health (collapse check)
| model | variance | effective_rank | mean_pairwise_cos | dim |
|---|---|---|---|---|
| student | 0.3706 | 24.2040 | 0.1890 | 768 |
| random | 0.2147 | 58.9447 | 0.7714 | 768 |

### Share of variance explained by each factor (eta-squared)
Rows marked `| within glacier` first subtract each glacier's mean embedding, so they show what the embedding encodes *about change over time* rather than which glacier it is.
| model | glacier identity | season | year | season | within glacier | year | within glacier |
|---|---|---|---|---|---|
| student | 0.0963 | 0.1803 | 0.4409 | 0.2003 | 0.4833 |
| random | 0.2030 | 0.0947 | 0.4364 | 0.1189 | 0.5418 |

### Linear probes (5-fold CV, whole glaciers held out)
| model | target | acc | balanced_acc | majority_chance | classes | n |
|---|---|---|---|---|---|---|
| student | season (4) | 0.6083 | 0.6089 | 0.2603 | 4 | 3000 |
| student | geographic cluster (6) | 0.4337 | 0.4040 | 0.3330 | 6 | 3000 |
| student | glacier size (area terciles) | 0.3700 | 0.3700 | 0.3430 | 3 | 3000 |
| student | latitude (terciles) | 0.4830 | 0.4832 | 0.3353 | 3 | 3000 |
| student | year | 0.7557 | 0.7522 | 0.1240 | 9 | 3000 |
| random | season (4) | 0.9987 | 0.9987 | 0.2603 | 4 | 3000 |
| random | geographic cluster (6) | 0.6843 | 0.6816 | 0.3330 | 6 | 3000 |
| random | glacier size (area terciles) | 0.4130 | 0.4133 | 0.3430 | 3 | 3000 |
| random | latitude (terciles) | 0.7187 | 0.7191 | 0.3353 | 3 | 3000 |
| random | year | 0.9840 | 0.9844 | 0.1240 | 9 | 3000 |

Geographic clusters are k-means groups of glacier centroids 46N,8E (n=128), 41N,73E (n=68), 43N,43E (n=49), 60N,7E (n=27), 47N,11E (n=78), 35N,73E (n=20). The manifest's `region` field holds glacier names rather than regions, so it cannot be probed.

A probe only supports 'the representation organises by X' when it clearly beats both `majority_chance` and the untrained baseline. Region/latitude/size accuracy can reflect glacier identity leaking through spectral appearance, since glaciers in one region look alike.

![](embeddings/fig_tsne.png)

## Test 3 - Temporal trajectories

369 held-out glaciers with >= 4 usable timestamps; means over glaciers with bootstrap 95% CIs (resampling glaciers).

| model | n_glaciers | path_ratio | path_ratio_95CI | spearman_gap_all | spearman_gap_all_95CI | spearman_gap_same_season | spearman_gap_same_season_95CI | spearman_pixel_same_season | spearman_pixel_same_season_95CI | partial_pixel_given_gap | partial_pixel_given_gap_95CI | seasonal_over_annual | seasonal_over_annual_95CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| student | 369 | 0.5491 | [0.537, 0.562] | 0.4243 | [0.412, 0.435] | 0.4589 | [0.449, 0.468] | 0.7678 | [0.760, 0.775] | 0.7347 | [0.725, 0.743] | 1.5745 | [1.510, 1.653] |
| random | 369 | 0.4659 | [0.455, 0.477] | 0.7058 | [0.696, 0.715] | 0.7647 | [0.756, 0.774] | 0.7349 | [0.726, 0.743] | 0.7875 | [0.776, 0.797] | 1.4383 | [1.397, 1.492] |

- `path_ratio` < 1: the true chronological order is smoother than random order.
- `spearman_gap_*`: does embedding distance grow with elapsed time (all pairs / same-season pairs only)?
- `spearman_pixel_same_season` and `partial_pixel_given_gap`: does embedding distance track pixel-space change between same-season dates, and does it still do so once elapsed time is regressed out?
- `seasonal_over_annual` > 1: seasons differ more than the same season does year-on-year, i.e. the seasonal cycle dominates the embedding.

Mean pixel-change-vs-gap (same season) is 0.33: if this is near zero the pixel proxy mostly measures noise, and the embedding-vs-pixel correlations should be read accordingly.

**Caveat.** Pixel change is a proxy, not a retreat measurement. A positive correlation means the embedding moves when the scene looks different; it does not show that it encodes glacier retreat specifically.

![](trajectories/fig_examples.png)
![](trajectories/fig_summary.png)

## Test 4 - Retrieval

12135 usable held-out timestamps from 369 glaciers; every timestamp is a query against all others.

### Task A - glacier-identity retrieval (all test timestamps as the pool)
| representation | P@1 | P@5 | mAP | chance_P@1 | n_queries |
|---|---|---|---|---|---|
| student | 0.3881 | 0.1830 | 0.0343 | 0.0027 | 12135 |
| random | 0.1361 | 0.0607 | 0.0150 | 0.0027 | 12135 |
| raw pixels (32x32) | 0.9459 | 0.8897 | 0.3356 | 0.0027 | 12135 |

### Task B - similar state within a glacier (candidates = same glacier only)
| representation | top1_same_season | chance_same_season | hit@1_same_season_adjacent_year | chance_adjacent_year | median_top1_time_offset_yr | mean_candidate_time_offset_yr | n_queries |
|---|---|---|---|---|---|---|---|
| student | 0.5117 | 0.2292 | 0.2204 | 0.0534 | 1.5551 | 3.0037 | 12135 |
| random | 0.2789 | 0.2292 | 0.2684 | 0.0534 | 0.5476 | 3.0037 | 12135 |
| raw pixels (32x32) | 0.6761 | 0.2292 | 0.2994 | 0.0534 | 1.6564 | 3.0037 | 12135 |

Read each row against its chance column. Raw pixels are a legitimate baseline: if they match or beat the trained model on a task, that task does not demonstrate the benefit of pretraining. Identity retrieval measures appearance, so it is not evidence about temporal reasoning; Task B is the more relevant one.

![](retrieval/fig_neighbours.png)

## Test 5 - Robustness

Embedding drift uses the `student` backbone; Head 2 error uses the student path it was trained on. Means over glaciers with bootstrap 95% CIs.

### A. Missing observations (random drop, 3 repeats per glacier)
| condition | n_glaciers | drift | drift_95CI | seq_drift | seq_drift_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| dropped 0% (full) | 370 | 0.0000 | [0.000, 0.000] | 0.0000 | [0.000, 0.000] | 2.6088 | [2.593, 2.626] |
| dropped 10% | 370 | 0.0014 | [0.001, 0.002] | 0.0085 | [0.007, 0.010] | 2.6116 | [2.593, 2.633] |
| dropped 25% | 370 | 0.0058 | [0.005, 0.007] | 0.0306 | [0.026, 0.036] | 2.6232 | [2.605, 2.642] |
| dropped 50% | 370 | 0.0444 | [0.039, 0.050] | 0.1888 | [0.174, 0.204] | 2.6481 | [2.626, 2.671] |
| dropped 75% | 370 | 0.1718 | [0.160, 0.183] | 0.5584 | [0.540, 0.579] | 2.7346 | [2.702, 2.768] |

### B. Short sequences (first / last L timestamps)
| condition | n_glaciers | drift | drift_95CI | seq_drift | seq_drift_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| L=2 | 370 | 0.3381 | [0.329, 0.348] | 0.5291 | [0.512, 0.545] | 0.0517 | [0.048, 0.055] |
| L=3 | 370 | 0.2327 | [0.226, 0.239] | 0.3290 | [0.313, 0.345] | 0.1489 | [0.145, 0.153] |
| L=4 | 370 | 0.2435 | [0.237, 0.250] | 0.3038 | [0.289, 0.320] | 0.2153 | [0.211, 0.219] |
| L=6 | 370 | 0.2755 | [0.270, 0.281] | 0.3007 | [0.287, 0.316] | 0.2881 | [0.284, 0.292] |
| L=8 | 370 | 0.2797 | [0.275, 0.285] | 0.3034 | [0.291, 0.318] | 0.3731 | [0.369, 0.377] |
| L=12 | 370 | 0.2515 | [0.247, 0.256] | 0.2991 | [0.287, 0.313] | 0.6189 | [0.612, 0.626] |
| L=16 | 370 | 0.1042 | [0.101, 0.107] | 0.2057 | [0.191, 0.222] | 0.9236 | [0.917, 0.930] |
| L=24 | 370 | 0.2877 | [0.275, 0.302] | 0.8712 | [0.861, 0.881] | 1.8458 | [1.837, 1.856] |

Sequence-level re-identification between two non-overlapping windows of one glacier:
| window_length | n_glaciers | top1_reidentification | chance |
|---|---|---|---|
| 2 | 370 | 0.0054 | 0.0027 |
| 3 | 370 | 0.0081 | 0.0027 |
| 4 | 370 | 0.0027 | 0.0027 |
| 6 | 370 | 0.0027 | 0.0027 |
| 8 | 370 | 0.0027 | 0.0027 |
| 12 | 370 | 0.0027 | 0.0027 |
| 16 | 370 | 0.0162 | 0.0027 |

### C. Observed cloud cover
| cloud_pct_bin | n_timestamps | mean_dist_to_glacier_centroid | head2_MAE_yr_(pair max cloud) | n_pairs |
|---|---|---|---|---|
| <5% | 10955 | 0.5099 | 2.5063 | 88276 |
| 5-20% | 1180 | 0.4115 | 3.0346 | 19859 |
| 20-50% | 0 | nan | nan | 0 |
| >=50% | 0 | nan | nan | 0 |

### D. Simulated cloud occlusion
| condition | n_glaciers | drift | drift_95CI | usable_fraction | usable_fraction_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| 10% of each image occluded | 24 | 0.0101 | [0.008, 0.012] | 0.9051 | [0.865, 0.941] | 2.6094 | [2.558, 2.657] |
| 25% of each image occluded | 24 | 0.0295 | [0.026, 0.034] | 0.8889 | [0.845, 0.928] | 2.6142 | [2.559, 2.668] |
| 50% of each image occluded | 24 | 0.0858 | [0.075, 0.099] | 0.6759 | [0.573, 0.772] | 2.7334 | [2.460, 3.167] |

**How to read this.** Drift measures how much context matters, not whether the output is wrong; the task-facing numbers are Head 2 MAE and re-identification. A flat Head 2 MAE as timestamps are removed supports the variable-length claim; a sharp rise at small L or high drop rates shows where the model needs context. The observed-cloud bins confound cloud with season (winter scenes are cloudier), so prefer the simulated occlusion for a controlled statement.

![](robustness/fig_missing_and_length.png)
![](robustness/fig_clouds.png)
