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
