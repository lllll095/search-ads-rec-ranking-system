# Model Comparison Report

The table is sorted by AUC in descending order and LogLoss in ascending order.

| experiment_name | model_type | n_hash_features | embed_dim | hidden_dims | dropout | enable_feature_engineering | min_category_freq | cross_pairs | nrows | train_samples | valid_samples | click_rate | auc | logloss | epochs | batch_size | learning_rate | weight_decay | model_path | timestamp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| criteo_1m_500k_deepfm_hash65536_rare10_emb8_e5 | deepfm | 65536.000000 | 8.000000 | 128,64 | 0.200000 | True | 10.000000 | nan | 500000.000000 | 400000 | 100000 | 0.255830 | 0.780124 | 0.467327 | 5.000000 | 4096.000000 | 0.001000 | 0.000001 | reports/criteo_1m_500k_deepfm_hash65536_rare10_emb8_e5.pt | 2026-05-19 14:51:21 |
| criteo_1m_500k_lr_hash65536_rare10 | hashing | 65536.000000 | nan | nan | nan | True | 10.000000 | nan | 500000.000000 | 400000 | 100000 | 0.255830 | 0.777510 | 0.470988 | nan | nan | nan | nan | reports/lr_hashing_65536_fe.joblib | 2026-05-19 14:47:47 |
| criteo_1m_500k_fm_hash65536_rare10_emb8_e3 | fm | 65536.000000 | 8.000000 | nan | nan | True | 10.000000 | nan | 500000.000000 | 400000 | 100000 | 0.255830 | 0.776468 | 0.470355 | 3.000000 | 4096.000000 | 0.001000 | 0.000001 | reports/criteo_1m_500k_fm_hash65536_rare10_emb8_e3.pt | 2026-05-19 14:49:19 |
