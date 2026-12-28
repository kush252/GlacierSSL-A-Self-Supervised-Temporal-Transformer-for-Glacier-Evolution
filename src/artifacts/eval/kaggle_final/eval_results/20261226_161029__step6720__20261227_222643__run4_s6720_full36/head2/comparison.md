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
