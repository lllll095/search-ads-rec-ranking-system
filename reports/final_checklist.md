# Final Project Checklist

## 1. Core Code Checklist

The following core modules should exist:

```text
main.py
src/data/preprocess_criteo.py
src/data/ctr_torch_dataset.py
src/features/hash_features.py
src/features/feature_engineering.py
src/models/lr_baseline.py
src/models/lr_hashing_baseline.py
src/models/fm_model.py
src/models/deepfm_model.py
src/training/train_fm.py
src/training/train_deepfm.py
src/evaluation/metrics.py
src/evaluation/compare_experiments.py
src/analysis/analyze_categorical_features.py
src/serving/rank_candidates.py
src/serving/api.py
src/serving/build_rank_request.py
src/serving/api_client.py
src/utils/experiment_logger.py
```

---

## 2. Documentation Checklist

The following documentation files should exist:

```text
README.md
reports/project_summary.md
reports/interview_script.md
reports/resume_description.md
reports/final_checklist.md
```

---

## 3. Experiment Report Checklist

The following experiment outputs are useful for project display:

```text
reports/metrics.csv
reports/model_comparison_criteo_100k.md
reports/model_comparison_criteo_500k.md
reports/feature_analysis/categorical_feature_analysis.md
reports/ranking/top20_candidates.csv
reports/ranking/sample_rank_request_auto.json
reports/ranking/rank_response.json
```

Some files may be ignored by Git depending on `.gitignore`. That is fine if they are too large or generated outputs.

---

## 4. Data Checklist

Raw data should be placed locally under:

```text
data/raw/criteo/Criteo_1M_with_nans.csv
```

Raw data should not be uploaded to GitHub.

The `.gitignore` file should include:

```text
data/raw/
data/processed/
*.joblib
*.pt
*.pkl
*.pth
__pycache__/
```

---

## 5. Model Checklist

At least one sklearn ranking model should exist locally for FastAPI serving:

```text
reports/lr_hashing_65536_fe.joblib
```

This model is used by:

```text
src/serving/api.py
src/serving/rank_candidates.py
```

FM and DeepFM checkpoints may exist locally:

```text
reports/*.pt
```

They are not required for the current API service.

---

## 6. Reproduction Commands

### 6.1 Train LR Baseline

```bash
python main.py \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 500000 \
  --model_type hashing \
  --n_hash_features 65536 \
  --min_category_freq 10 \
  --experiment_name criteo_1m_500k_lr_hash65536_rare10
```

### 6.2 Train FM

```bash
python -m src.training.train_fm \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 500000 \
  --n_hash_features 65536 \
  --min_category_freq 10 \
  --embed_dim 8 \
  --epochs 3 \
  --batch_size 4096 \
  --lr 0.001 \
  --experiment_name criteo_1m_500k_fm_hash65536_rare10_emb8_e3
```

### 6.3 Train DeepFM

```bash
python -m src.training.train_deepfm \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 500000 \
  --n_hash_features 65536 \
  --min_category_freq 10 \
  --embed_dim 8 \
  --hidden_dims 128,64 \
  --dropout 0.2 \
  --epochs 5 \
  --batch_size 4096 \
  --lr 0.001 \
  --experiment_name criteo_1m_500k_deepfm_hash65536_rare10_emb8_e5
```

### 6.4 Compare Experiments

```bash
python -m src.evaluation.compare_experiments \
  --data_keyword Criteo_1M_with_nans.csv \
  --min_nrows 500000 \
  --report_path reports/model_comparison_criteo_500k.md
```

---

## 7. API Service Checklist

### 7.1 Start API Service

```bash
uvicorn src.serving.api:app --reload --host 127.0.0.1 --port 8000
```

### 7.2 Health Check

```bash
curl http://127.0.0.1:8000/health
```

### 7.3 Build Request

```bash
python -m src.serving.build_rank_request \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 10000 \
  --sample_size 50 \
  --top_k 10 \
  --output_path reports/ranking/sample_rank_request_auto.json
```

### 7.4 Call API

```bash
python -m src.serving.api_client \
  --request_path reports/ranking/sample_rank_request_auto.json \
  --output_path reports/ranking/rank_response.json
```

### 7.5 PowerShell Demo

```powershell
.\scripts\run_api_demo.ps1
```

---

## 8. Main Results to Remember

### 100k Criteo

```text
LR + hashing + rare10:
AUC     = 0.763289
LogLoss = 0.458487

FM + hashing + rare10:
AUC     = 0.771264
LogLoss = 0.446172

DeepFM + hashing + rare10:
AUC     = 0.772018
LogLoss = 0.446883
```

### 500k Criteo

```text
LR + hashing + rare10:
AUC     = 0.777510
LogLoss = 0.470988

FM + hashing + rare10:
AUC     = 0.776468
LogLoss = 0.470355

DeepFM + hashing + rare10:
AUC     = 0.780124
LogLoss = 0.467327
```

---

## 9. Final Project Story

The final project story is:

```text
I started with a standard LR CTR baseline.
Then I introduced feature hashing for high-cardinality categorical features.
I added rare category filtering to handle long-tail sparse categories.
I analyzed categorical fields and tested manual cross features.
Manual crossing was not stable, so I implemented FM and DeepFM.
FM and DeepFM improved interaction modeling.
DeepFM achieved the best result on the 500k Criteo subset.
Finally, I built offline Top-K ranking and FastAPI online ranking service.
```

---

## 10. Final Git Checklist

Before pushing to GitHub:

```bash
git status
git add .
git commit -m "Finalize CTR ranking project documentation"
```

Make sure not to upload:

```text
raw data
large model checkpoints
kaggle.json
virtual environment
__pycache__
```

Then push when network is available:

```bash
git push -u origin phase5-project-documentation
```