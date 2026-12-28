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
