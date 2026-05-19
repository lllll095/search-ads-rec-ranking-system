# Model Comparison Report

The table is sorted by AUC in descending order and LogLoss in ascending order.

| experiment_name | model_type | n_hash_features | enable_feature_engineering | min_category_freq | cross_pairs | nrows | train_samples | valid_samples | click_rate | auc | logloss | model_path | timestamp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| criteo_1m_100k_hash65536_rare10 | hashing | 65536.000000 | True | 10.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.763289 | 0.458487 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 21:11:05 |
| criteo_1m_100k_hash262144 | hashing | 262144.000000 | False | 1.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.759044 | 0.474238 | reports/lr_hashing_262144.joblib | 2026-05-18 21:14:12 |
| criteo_1m_100k_hash65536_rare10_cross | hashing | 65536.000000 | True | 10.000000 | C1:C2,C3:C4,C5:C6 | 100000.000000 | 80000 | 20000 | 0.226630 | 0.758555 | 0.464472 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 21:12:51 |
| criteo_1m_100k_hash65536\ | hashing | 65536.000000 | False | 1.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.752242 | 0.483241 | reports/lr_hashing_65536.joblib | 2026-05-18 21:04:30 |
| criteo_1m_100k_hash65536\ | hashing | 65536.000000 | False | 1.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.749466 | 0.489069 | reports/lr_hashing_65536.joblib | 2026-05-18 21:08:56 |
| lr_hash_4096 | hashing | 4096.000000 | nan | nan | nan | nan | 4000 | 1000 | 0.334200 | 0.532179 | 0.848613 | reports/lr_hashing_4096.joblib | 2026-05-18 19:53:50 |
| lr_onehot | onehot | nan | nan | nan | nan | nan | 4000 | 1000 | 0.334200 | 0.526060 | 0.920646 | reports/lr_onehot_baseline.joblib | 2026-05-18 19:53:34 |
| lr_hash_65536 | hashing | 65536.000000 | nan | nan | nan | nan | 4000 | 1000 | 0.334200 | 0.525548 | 0.917174 | reports/lr_hashing_65536.joblib | 2026-05-18 19:53:59 |
| lr_hash_65536_rare20 | hashing | 65536.000000 | True | 20.000000 | nan | nan | 4000 | 1000 | 0.334200 | 0.525548 | 0.917180 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 20:30:24 |
| lr_hash_65536_no_fe | hashing | 65536.000000 | False | 1.000000 | nan | nan | 4000 | 1000 | 0.334200 | 0.525535 | 0.917181 | reports/lr_hashing_65536.joblib | 2026-05-18 20:30:13 |
| lr_hash_262144 | hashing | 262144.000000 | nan | nan | nan | nan | 4000 | 1000 | 0.334200 | 0.525296 | 0.922977 | reports/lr_hashing_262144.joblib | 2026-05-18 19:54:08 |
| lr_hash_65536_rare20_cross | hashing | 65536.000000 | True | 20.000000 | C1:C2,C3:C4,C5:C6 | nan | 4000 | 1000 | 0.334200 | 0.523507 | 0.929356 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 20:30:35 |
