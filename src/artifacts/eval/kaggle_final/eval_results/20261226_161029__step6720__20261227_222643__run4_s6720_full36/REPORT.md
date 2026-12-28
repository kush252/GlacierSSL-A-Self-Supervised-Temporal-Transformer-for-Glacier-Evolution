# Evaluation report - `20261226_161029__step6720__20261227_222643__run4_s6720_full36`

- checkpoint: `/kaggle/input/notebooks/kushhhhhh16/glacier-train-run4/runs/20261226_161029/ckpt_latest.pt` (step 6720, epoch 19)
- backbone evaluated: `student` | split: `test` | glaciers: 370 | timestamps: 13320
- config + seed + git state: see `run_manifest.json`
- every number below is also in `summary.json`; per-test details are in the sub-folders

## Test 1 - Head 2 (temporal distance)

Held-out glaciers: **369**, pairs: **142557**. Predictions use the **student** backbone + trained Head 2 (the path it was trained on). Errors in years; CIs resample glaciers.

**MAE 2.226 yr** (95% CI 2.213-2.239), RMSE 2.918 yr, Spearman 0.027.

### Per gap range
| gap_range_yr | n_pairs | mae_yr | bias_yr |
|---|---|---|---|
| <0.5 | 11976 | 0.5846 | 0.5846 |
| 0.5-1 | 15568 | 0.1925 | 0.1658 |
| 1-2 | 27905 | 0.5991 | -0.5783 |
| 2-4 | 43928 | 2.0202 | -2.0202 |
| >=4 | 43180 | 4.6744 | -4.6744 |

### Head 2 vs controls (head2_archi.md section 8)
| predictor | features | n_pairs | MAE_yr | MAE_95CI | RMSE_yr | Spearman |
|---|---|---|---|---|---|---|
| Head 2 (trained, student) | time-blind TET (firewall) | 142557 | 2.2258 | [2.213, 2.239] | 2.9179 | 0.0266 |
| metadata: train-mean gap | metadata only (no images, no true gap) | 142557 | 1.7204 | [1.714, 1.727] | 2.0427 | nan |
| metadata: train-median gap | metadata only (no images, no true gap) | 142557 | 1.6877 | [1.680, 1.696] | 2.0562 | nan |
| metadata: linear(index diff, length, season diff) | metadata only (no images, no true gap) | 142557 | 0.0855 | [0.085, 0.086] | 0.1046 | 0.9983 |
| metadata: boosted trees(index diff, length, season diff) | metadata only (no images, no true gap) | 142557 | 0.0854 | [0.085, 0.086] | 0.1046 | 0.9983 |
| ridge probe [student] timestamp_out | post-TET (dates visible to TET) | 142557 | 1.6262 | [1.617, 1.636] | 2.0008 | 0.2649 |
| ridge probe [student] timestamp_out_blind | post-TET, time-blind (firewall) | 142557 | 1.6865 | [1.678, 1.695] | 2.0986 | 0.0686 |
| ridge probe [student] visual_pool | pre-TET appearance only | 142557 | 1.6880 | [1.679, 1.697] | 2.1013 | 0.0588 |
| ridge probe [random] timestamp_out | post-TET (dates visible to TET) | 142557 | 0.1729 | [0.169, 0.176] | 0.2368 | 0.9954 |
| ridge probe [random] timestamp_out_blind | post-TET, time-blind (firewall) | 142557 | 1.6850 | [1.676, 1.694] | 2.0914 | 0.0704 |
| ridge probe [random] visual_pool | pre-TET appearance only | 142557 | 1.6885 | [1.680, 1.697] | 2.1000 | 0.0620 |
| ridge probe [pretrained] timestamp_out | post-TET (dates visible to TET) | 142557 | 0.0641 | [0.063, 0.066] | 0.0901 | 0.9994 |
| ridge probe [pretrained] timestamp_out_blind | post-TET, time-blind (firewall) | 142557 | 1.6757 | [1.667, 1.685] | 2.0792 | 0.1212 |
| ridge probe [pretrained] visual_pool | pre-TET appearance only | 142557 | 1.6757 | [1.667, 1.685] | 2.0814 | 0.1243 |

Pair-order invariance (Experiment G): max |pred(i,j) - pred(j,i)| = 3.58e-07 (should be ~0).

**How to read this.** Head 2 only shows learned *visual* temporal distance if it beats the metadata-only rows (which see index difference / length / season, never images) AND the pre-TET appearance probe is clearly better than the same probe on random weights. If the metadata rows win, the pair construction is making the task trivially easy; if the post-TET probe is strong but the pre-TET one is weak, the score comes mainly from the explicit date encoding in the TET. Either outcome is reportable; neither supports a claim that Head 2 measures glacier change.

![](head2/fig_calibration_error_head2.png)
![](head2/fig_gap_distribution_head2.png)

## Test 2 - Embedding analysis

12135 usable held-out timestamps from 369 glaciers; `student` backbone vs an untrained `random`, `pretrained` baseline(s) of the same architecture.

### Embedding health (collapse check)
| model | variance | effective_rank | mean_pairwise_cos | dim |
|---|---|---|---|---|
| student | 0.5605 | 16.8225 | 0.2743 | 768 |
| random | 0.2071 | 61.3414 | 0.7792 | 768 |
| pretrained | 0.0765 | 29.4641 | 0.9222 | 768 |

### Share of variance explained by each factor (eta-squared)
Rows marked `| within glacier` first subtract each glacier's mean embedding, so they show what the embedding encodes *about change over time* rather than which glacier it is.
| model | glacier identity | season | year | season | within glacier | year | within glacier |
|---|---|---|---|---|---|
| student | 0.1103 | 0.3989 | 0.0126 | 0.4466 | 0.0146 |
| random | 0.2417 | 0.1138 | 0.3389 | 0.1500 | 0.4422 |
| pretrained | 0.0553 | 0.0359 | 0.8255 | 0.0380 | 0.8637 |

### Linear probes (5-fold CV, whole glaciers held out)
| model | target | acc | balanced_acc | majority_chance | classes | n |
|---|---|---|---|---|---|---|
| student | season (4) | 0.7833 | 0.7827 | 0.2603 | 4 | 3000 |
| student | geographic cluster (6) | 0.5960 | 0.5765 | 0.3330 | 6 | 3000 |
| student | glacier size (area terciles) | 0.4033 | 0.4039 | 0.3430 | 3 | 3000 |
| student | latitude (terciles) | 0.6217 | 0.6217 | 0.3353 | 3 | 3000 |
| student | year | 0.7557 | 0.7556 | 0.1240 | 9 | 3000 |
| random | season (4) | 0.9990 | 0.9990 | 0.2603 | 4 | 3000 |
| random | geographic cluster (6) | 0.6943 | 0.7253 | 0.3330 | 6 | 3000 |
| random | glacier size (area terciles) | 0.4200 | 0.4203 | 0.3430 | 3 | 3000 |
| random | latitude (terciles) | 0.6883 | 0.6886 | 0.3353 | 3 | 3000 |
| random | year | 0.9810 | 0.9815 | 0.1240 | 9 | 3000 |
| pretrained | season (4) | 1.0000 | 1.0000 | 0.2603 | 4 | 3000 |
| pretrained | geographic cluster (6) | 0.7200 | 0.7197 | 0.3330 | 6 | 3000 |
| pretrained | glacier size (area terciles) | 0.4783 | 0.4796 | 0.3430 | 3 | 3000 |
| pretrained | latitude (terciles) | 0.6987 | 0.6989 | 0.3353 | 3 | 3000 |
| pretrained | year | 0.9873 | 0.9877 | 0.1240 | 9 | 3000 |

Geographic clusters are k-means groups of glacier centroids 46N,8E (n=128), 41N,73E (n=68), 43N,43E (n=49), 60N,7E (n=27), 47N,11E (n=78), 35N,73E (n=20). The manifest's `region` field holds glacier names rather than regions, so it cannot be probed.

A probe only supports 'the representation organises by X' when it clearly beats both `majority_chance` and the untrained baseline. Region/latitude/size accuracy can reflect glacier identity leaking through spectral appearance, since glaciers in one region look alike.

![](embeddings/fig_tsne.png)

## Test 3 - Temporal trajectories

369 held-out glaciers with >= 4 usable timestamps; means over glaciers with bootstrap 95% CIs (resampling glaciers).

| model | n_glaciers | path_ratio | path_ratio_95CI | spearman_gap_all | spearman_gap_all_95CI | spearman_gap_same_season | spearman_gap_same_season_95CI | spearman_pixel_same_season | spearman_pixel_same_season_95CI | partial_pixel_given_gap | partial_pixel_given_gap_95CI | seasonal_over_annual | seasonal_over_annual_95CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| student | 369 | 1.0843 | [1.075, 1.095] | -0.0316 | [-0.038, -0.026] | 0.0074 | [-0.002, 0.018] | 0.7634 | [0.753, 0.773] | 0.7659 | [0.755, 0.776] | 2.6705 | [2.592, 2.757] |
| random | 369 | 0.5785 | [0.567, 0.590] | 0.6059 | [0.594, 0.619] | 0.7309 | [0.719, 0.743] | 0.5648 | [0.550, 0.578] | 0.7637 | [0.753, 0.773] | 1.6934 | [1.652, 1.742] |
| pretrained | 369 | 0.1247 | [0.119, 0.130] | 0.9750 | [0.974, 0.976] | 0.9715 | [0.970, 0.972] | 0.1640 | [0.154, 0.175] | 0.4079 | [0.391, 0.425] | 0.6789 | [0.662, 0.695] |

- `path_ratio` < 1: the true chronological order is smoother than random order.
- `spearman_gap_*`: does embedding distance grow with elapsed time (all pairs / same-season pairs only)?
- `spearman_pixel_same_season` and `partial_pixel_given_gap`: does embedding distance track pixel-space change between same-season dates, and does it still do so once elapsed time is regressed out?
- `seasonal_over_annual` > 1: seasons differ more than the same season does year-on-year, i.e. the seasonal cycle dominates the embedding.

Mean pixel-change-vs-gap (same season) is 0.07: if this is near zero the pixel proxy mostly measures noise, and the embedding-vs-pixel correlations should be read accordingly.

**Caveat.** Pixel change is a proxy, not a retreat measurement. A positive correlation means the embedding moves when the scene looks different; it does not show that it encodes glacier retreat specifically.

![](trajectories/fig_examples.png)
![](trajectories/fig_summary.png)

## Test 4 - Retrieval

12135 usable held-out timestamps from 369 glaciers; every timestamp is a query against all others.

### Task A - glacier-identity retrieval (all test timestamps as the pool)
| representation | P@1 | P@5 | mAP | chance_P@1 | n_queries |
|---|---|---|---|---|---|
| student | 0.1370 | 0.0738 | 0.0177 | 0.0027 | 12135 |
| random | 0.1338 | 0.0608 | 0.0160 | 0.0027 | 12135 |
| pretrained | 0.1005 | 0.0382 | 0.0080 | 0.0027 | 12135 |
| raw pixels (32x32) | 0.9492 | 0.9239 | 0.3997 | 0.0027 | 12135 |

### Task B - similar state within a glacier (candidates = same glacier only)
| representation | top1_same_season | chance_same_season | hit@1_same_season_adjacent_year | chance_adjacent_year | median_top1_time_offset_yr | mean_candidate_time_offset_yr | n_queries |
|---|---|---|---|---|---|---|---|
| student | 0.6888 | 0.2292 | 0.1665 | 0.0534 | 2.9104 | 3.0037 | 12135 |
| random | 0.3209 | 0.2292 | 0.3084 | 0.0534 | 0.7310 | 3.0037 | 12135 |
| pretrained | 0.0232 | 0.2292 | 0.0236 | 0.0534 | 0.2053 | 3.0037 | 12135 |
| raw pixels (32x32) | 0.7287 | 0.2292 | 0.2317 | 0.0534 | 2.0178 | 3.0037 | 12135 |

Read each row against its chance column. Raw pixels are a legitimate baseline: if they match or beat the trained model on a task, that task does not demonstrate the benefit of pretraining. Identity retrieval measures appearance, so it is not evidence about temporal reasoning; Task B is the more relevant one.

![](retrieval/fig_neighbours.png)

## Test 5 - Robustness

Embedding drift uses the `student` backbone; Head 2 error uses the student path it was trained on. Means over glaciers with bootstrap 95% CIs.

### A. Missing observations (random drop, 3 repeats per glacier)
| condition | n_glaciers | drift | drift_95CI | seq_drift | seq_drift_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| dropped 0% (full) | 370 | 0.0000 | [0.000, 0.000] | 0.0000 | [0.000, 0.000] | 2.2268 | [2.212, 2.243] |
| dropped 10% | 370 | 0.0003 | [0.000, 0.000] | 0.0002 | [0.000, 0.000] | 2.2267 | [2.209, 2.247] |
| dropped 25% | 370 | 0.0009 | [0.001, 0.001] | 0.0005 | [0.000, 0.001] | 2.2327 | [2.216, 2.251] |
| dropped 50% | 370 | 0.0053 | [0.005, 0.006] | 0.0024 | [0.002, 0.003] | 2.2212 | [2.198, 2.244] |
| dropped 75% | 370 | 0.0256 | [0.024, 0.027] | 0.0107 | [0.010, 0.011] | 2.2339 | [2.201, 2.269] |

### B. Short sequences (first / last L timestamps)
| condition | n_glaciers | drift | drift_95CI | seq_drift | seq_drift_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| L=2 | 370 | 0.9085 | [0.892, 0.923] | 1.8889 | [1.887, 1.890] | 0.6710 | [0.652, 0.690] |
| L=3 | 370 | 0.7823 | [0.766, 0.798] | 1.8870 | [1.886, 1.889] | 0.4980 | [0.485, 0.511] |
| L=4 | 370 | 0.7818 | [0.768, 0.796] | 1.8861 | [1.885, 1.888] | 0.4365 | [0.425, 0.449] |
| L=6 | 370 | 0.7235 | [0.711, 0.736] | 1.8755 | [1.874, 1.877] | 0.4211 | [0.413, 0.429] |
| L=8 | 370 | 0.6316 | [0.620, 0.643] | 1.8444 | [1.842, 1.846] | 0.4231 | [0.418, 0.428] |
| L=12 | 370 | 0.0998 | [0.094, 0.105] | 0.2531 | [0.226, 0.278] | 0.5570 | [0.553, 0.562] |
| L=16 | 370 | 0.0063 | [0.006, 0.007] | 0.0257 | [0.025, 0.026] | 0.7716 | [0.767, 0.777] |
| L=24 | 370 | 0.0397 | [0.039, 0.040] | 0.0237 | [0.023, 0.024] | 1.3360 | [1.328, 1.345] |

Sequence-level re-identification between two non-overlapping windows of one glacier:
| window_length | n_glaciers | top1_reidentification | chance |
|---|---|---|---|
| 2 | 370 | 0.0162 | 0.0027 |
| 3 | 370 | 0.0135 | 0.0027 |
| 4 | 370 | 0.0324 | 0.0027 |
| 6 | 370 | 0.0351 | 0.0027 |
| 8 | 370 | 0.0459 | 0.0027 |
| 12 | 370 | 0.0135 | 0.0027 |
| 16 | 370 | 0.0865 | 0.0027 |

### C. Observed cloud cover
| cloud_pct_bin | n_timestamps | mean_dist_to_glacier_centroid | head2_MAE_yr_(pair max cloud) | n_pairs |
|---|---|---|---|---|
| <5% | 10955 | 0.4161 | 2.1314 | 88276 |
| 5-20% | 1180 | 0.4303 | 2.6258 | 19859 |
| 20-50% | 0 | nan | nan | 0 |
| >=50% | 0 | nan | nan | 0 |

### D. Simulated cloud occlusion
| condition | n_glaciers | drift | drift_95CI | usable_fraction | usable_fraction_95CI | mae | mae_95CI |
|---|---|---|---|---|---|---|---|
| 10% of each image occluded | 24 | 0.0017 | [0.001, 0.002] | 0.9051 | [0.865, 0.941] | 2.2324 | [2.184, 2.276] |
| 25% of each image occluded | 24 | 0.0068 | [0.006, 0.008] | 0.8889 | [0.845, 0.928] | 2.2343 | [2.182, 2.286] |
| 50% of each image occluded | 24 | 0.0247 | [0.022, 0.028] | 0.6759 | [0.573, 0.772] | 2.3431 | [2.082, 2.760] |

**How to read this.** Drift measures how much context matters, not whether the output is wrong; the task-facing numbers are Head 2 MAE and re-identification. A flat Head 2 MAE as timestamps are removed supports the variable-length claim; a sharp rise at small L or high drop rates shows where the model needs context. The observed-cloud bins confound cloud with season (winter scenes are cloudier), so prefer the simulated occlusion for a controlled statement.

![](robustness/fig_missing_and_length.png)
![](robustness/fig_clouds.png)
