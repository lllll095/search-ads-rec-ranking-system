# Model Comparison Report

The table is sorted by AUC in descending order and LogLoss in ascending order.

| experiment_name | model_type | n_hash_features | nrows | train_samples | valid_samples | click_rate | auc | logloss | model_path | timestamp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr_hash_4096 | hashing | 4096.000000 | nan | 4000 | 1000 | 0.334200 | 0.532179 | 0.848613 | reports/lr_hashing_4096.joblib | 2026-05-18 19:53:50 |
| lr_onehot | onehot | nan | nan | 4000 | 1000 | 0.334200 | 0.526060 | 0.920646 | reports/lr_onehot_baseline.joblib | 2026-05-18 19:53:34 |
| lr_hash_65536 | hashing | 65536.000000 | nan | 4000 | 1000 | 0.334200 | 0.525548 | 0.917174 | reports/lr_hashing_65536.joblib | 2026-05-18 19:53:59 |
| lr_hash_262144 | hashing | 262144.000000 | nan | 4000 | 1000 | 0.334200 | 0.525296 | 0.922977 | reports/lr_hashing_262144.joblib | 2026-05-18 19:54:08 |
