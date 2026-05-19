# Model Comparison Report

The table is sorted by AUC in descending order and LogLoss in ascending order.

| experiment_name | model_type | n_hash_features | enable_feature_engineering | min_category_freq | cross_pairs | nrows | train_samples | valid_samples | click_rate | auc | logloss | model_path | timestamp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| criteo_1m_100k_hash65536_rare10 | hashing | 65536.000000 | True | 10.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.763289 | 0.458487 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 21:11:05 |
| criteo_1m_100k_hash65536_rare10 | hashing | 65536.000000 | True | 10.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.763289 | 0.458488 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 21:18:55 |
| criteo_1m_100k_hash65536_rare10_cross_stable | hashing | 65536.000000 | True | 10.000000 | C3:C15,C12:C15,C21:C15 | 100000.000000 | 80000 | 20000 | 0.226630 | 0.760126 | 0.463996 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 21:50:07 |
| criteo_1m_100k_hash262144 | hashing | 262144.000000 | False | 1.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.759044 | 0.474238 | reports/lr_hashing_262144.joblib | 2026-05-18 21:14:12 |
| criteo_1m_100k_hash65536_rare10_cross | hashing | 65536.000000 | True | 10.000000 | C1:C2,C3:C4,C5:C6 | 100000.000000 | 80000 | 20000 | 0.226630 | 0.758555 | 0.464472 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 21:12:51 |
| criteo_1m_100k_hash65536_rare10_cross_balanced | hashing | 65536.000000 | True | 10.000000 | C7:C24,C7:C15,C3:C15 | 100000.000000 | 80000 | 20000 | 0.226630 | 0.754337 | 0.474674 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 21:51:34 |
| criteo_1m_100k_hash65536_rare10_cross_aggressive | hashing | 65536.000000 | True | 10.000000 | C3:C7,C12:C7,C21:C7 | 100000.000000 | 80000 | 20000 | 0.226630 | 0.753652 | 0.472968 | reports/lr_hashing_65536_fe.joblib | 2026-05-18 21:48:41 |
| criteo_1m_100k_hash65536\ | hashing | 65536.000000 | False | 1.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.752242 | 0.483241 | reports/lr_hashing_65536.joblib | 2026-05-18 21:04:30 |
| criteo_1m_100k_hash65536\ | hashing | 65536.000000 | False | 1.000000 | nan | 100000.000000 | 80000 | 20000 | 0.226630 | 0.749466 | 0.489069 | reports/lr_hashing_65536.joblib | 2026-05-18 21:08:56 |
