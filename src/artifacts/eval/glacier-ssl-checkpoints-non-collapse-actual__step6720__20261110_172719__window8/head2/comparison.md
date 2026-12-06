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
