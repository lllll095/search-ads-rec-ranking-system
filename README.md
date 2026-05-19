# Search / Ads / Recommendation CTR Ranking System

This project implements an end-to-end CTR prediction and ranking pipeline for search, advertising, and recommendation scenarios.

The project starts from a classic Logistic Regression CTR baseline, then progressively adds feature hashing, rare category filtering, categorical feature analysis, Factorization Machine, DeepFM, offline Top-K ranking, and a FastAPI-based online ranking service.

The main goal is to simulate a simplified industrial ranking system:

```text
Raw impression logs
    ↓
Feature preprocessing
    ↓
CTR model training
    ↓
Experiment tracking
    ↓
Model comparison
    ↓
Candidate scoring
    ↓
Top-K ranking
    ↓
FastAPI ranking service
```

---

## 1. Project Highlights

This project covers the core components of a search, advertising, and recommendation ranking pipeline:

- Real Criteo-style CTR data processing
- Numerical and categorical feature preprocessing
- Feature hashing for high-cardinality categorical features
- Rare category filtering for long-tail categorical values
- Logistic Regression CTR baseline
- Factorization Machine for second-order feature interactions
- DeepFM for nonlinear high-order feature interactions
- Experiment tracking with AUC and LogLoss
- Categorical feature analysis
- Offline Top-K candidate ranking
- FastAPI `/rank` online ranking service
- API request builder and API client demo

---

## 2. Problem Formulation

CTR prediction is formulated as a binary classification task.

```text
label = 1: clicked
label = 0: not clicked
```

Given user, ad, item, and context features, the model predicts:

```text
P(click = 1 | features)
```

The predicted CTR can be used as a ranking score:

```text
score(candidate) = predicted CTR
```

Candidates are then sorted by predicted CTR in descending order.

---

## 3. Dataset

This project uses a Criteo-style advertising click dataset.

Expected feature format:

```text
label / target
I1, I2, ..., I13
C1, C2, ..., C26
```

where:

- `I1-I13` are numerical features
- `C1-C26` are categorical features
- `label` or `target` is the click label

The project currently supports:

- Official Criteo TXT format
- CSV format with `label`
- CSV format with `target`
- CSV files with missing values and non-standard headers

Example data path used in this project:

```text
data/raw/criteo/Criteo_1M_with_nans.csv
```

Raw data files are not uploaded to GitHub. Please download the dataset separately and place it under:

```text
data/raw/criteo/
```

---

## 4. Project Structure

```text
search_ads_rec_project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── analysis/
│   │   └── analyze_categorical_features.py
│   │
│   ├── data/
│   │   ├── preprocess_criteo.py
│   │   └── ctr_torch_dataset.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── compare_experiments.py
│   │
│   ├── features/
│   │   ├── hash_features.py
│   │   └── feature_engineering.py
│   │
│   ├── models/
│   │   ├── lr_baseline.py
│   │   ├── lr_hashing_baseline.py
│   │   ├── fm_model.py
│   │   └── deepfm_model.py
│   │
│   ├── serving/
│   │   ├── rank_candidates.py
│   │   ├── api.py
│   │   ├── build_rank_request.py
│   │   └── api_client.py
│   │
│   ├── training/
│   │   ├── train_fm.py
│   │   └── train_deepfm.py
│   │
│   └── utils/
│       └── experiment_logger.py
│
├── reports/
│   ├── metrics.csv
│   ├── model_comparison_criteo_100k.md
│   ├── model_comparison_criteo_500k.md
│   ├── feature_analysis/
│   └── ranking/
│
├── scripts/
│   └── run_api_demo.ps1
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 5. Environment Setup

Create and activate a conda environment:

```bash
conda create -n sar python=3.10 -y
conda activate sar
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install PyTorch:

```bash
pip install torch
```

For CPU-only PyTorch installation:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Install FastAPI-related dependencies:

```bash
pip install fastapi uvicorn pydantic requests
```

---

## 6. Core Dependencies

Main Python packages:

```text
pandas
numpy
scikit-learn
joblib
torch
fastapi
uvicorn
pydantic
requests
```

---

## 7. Phase 1: Logistic Regression CTR Baseline

The first stage builds a basic CTR prediction pipeline.

Pipeline:

```text
Criteo-style data
    ↓
Missing value handling
    ↓
Numerical feature processing
    ↓
Categorical feature encoding
    ↓
Logistic Regression
    ↓
AUC / LogLoss evaluation
```

Run one-hot baseline:

```bash
python main.py \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 100000 \
  --model_type onehot \
  --experiment_name criteo_1m_100k_lr_onehot
```

Run hashing baseline:

```bash
python main.py \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 100000 \
  --model_type hashing \
  --n_hash_features 65536 \
  --experiment_name criteo_1m_100k_hash65536
```

Feature hashing is used because real CTR data contains high-cardinality categorical features. Instead of building a huge one-hot vocabulary, categorical tokens such as:

```text
C3=abc123
```

are mapped into fixed hashing buckets.

---

## 8. Phase 2: Feature Engineering

This phase adds rare category filtering and feature analysis.

### 8.1 Rare Category Filtering

Rare category filtering maps low-frequency categorical values to:

```text
__RARE__
```

Run LR + hashing + rare category filtering:

```bash
python main.py \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 100000 \
  --model_type hashing \
  --n_hash_features 65536 \
  --min_category_freq 10 \
  --experiment_name criteo_1m_100k_hash65536_rare10
```

This improves generalization because CTR data contains many long-tail categorical values.

### 8.2 Manual Cross Features

Manual feature crossing can be enabled with:

```bash
python main.py \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 100000 \
  --model_type hashing \
  --n_hash_features 65536 \
  --min_category_freq 10 \
  --cross_pairs C3:C15,C12:C15,C21:C15 \
  --experiment_name criteo_1m_100k_hash65536_rare10_cross
```

In our experiments, manually selected cross features did not consistently improve performance. This motivated the use of FM and DeepFM to learn feature interactions automatically.

### 8.3 Categorical Feature Analysis

Run categorical feature analysis:

```bash
python -m src.analysis.analyze_categorical_features \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 100000 \
  --min_category_freq 10 \
  --top_k 10 \
  --max_pair_fields 8
```

Outputs:

```text
reports/feature_analysis/single_categorical_features.csv
reports/feature_analysis/candidate_cross_pairs.csv
reports/feature_analysis/categorical_feature_analysis.md
```

The analysis includes:

- Cardinality of each categorical field
- Missing rate
- Rare sample rate
- Top category frequency
- Smoothed CTR AUC proxy
- Candidate cross-pair statistics

---

## 9. Phase 3: FM and DeepFM

### 9.1 Factorization Machine

Factorization Machine learns second-order feature interactions automatically.

FM formula:

```text
y = bias
  + sum_i w_i x_i
  + 1/2 * sum_f [ (sum_i v_if x_i)^2 - sum_i (v_if x_i)^2 ]
```

Run FM on 100k data:

```bash
python -m src.training.train_fm \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 100000 \
  --n_hash_features 65536 \
  --min_category_freq 10 \
  --embed_dim 8 \
  --epochs 3 \
  --batch_size 2048 \
  --lr 0.001 \
  --experiment_name criteo_1m_100k_fm_hash65536_rare10_emb8_e3
```

Run FM on 500k data:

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

### 9.2 DeepFM

DeepFM combines:

```text
Linear part:
    first-order feature effects

FM part:
    second-order feature interactions

Deep part:
    high-order nonlinear feature interactions
```

Run DeepFM on 100k data:

```bash
python -m src.training.train_deepfm \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 100000 \
  --n_hash_features 65536 \
  --min_category_freq 10 \
  --embed_dim 8 \
  --hidden_dims 128,64 \
  --dropout 0.2 \
  --epochs 3 \
  --batch_size 2048 \
  --lr 0.001 \
  --experiment_name criteo_1m_100k_deepfm_hash65536_rare10_emb8_e3
```

Run DeepFM on 500k data:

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

---

## 10. Experiment Tracking

Each training run automatically appends results to:

```text
reports/metrics.csv
```

The recorded fields include:

- Experiment name
- Model type
- Hashing dimension
- Embedding dimension
- Hidden dimensions
- Dropout
- Rare category threshold
- Number of rows
- Train / validation samples
- Click rate
- AUC
- LogLoss
- Model path
- Timestamp

Generate model comparison table:

```bash
python -m src.evaluation.compare_experiments
```

Generate comparison table for real Criteo 100k experiments:

```bash
python -m src.evaluation.compare_experiments \
  --data_keyword Criteo_1M_with_nans.csv \
  --min_nrows 100000 \
  --report_path reports/model_comparison_criteo_100k.md
```

Generate comparison table for real Criteo 500k experiments:

```bash
python -m src.evaluation.compare_experiments \
  --data_keyword Criteo_1M_with_nans.csv \
  --min_nrows 500000 \
  --report_path reports/model_comparison_criteo_500k.md
```

---

## 11. Main Experiment Results

### 11.1 Real Criteo 100k Results

| Model | Feature Setting | AUC | LogLoss |
|---|---|---:|---:|
| LR | hashing + rare10 | 0.763289 | 0.458487 |
| FM | hashing + rare10 | 0.771264 | 0.446172 |
| DeepFM | hashing + rare10 | 0.772018 | 0.446883 |

Observations:

- Rare category filtering significantly improves LR.
- FM improves over LR by learning second-order interactions.
- DeepFM achieves the highest AUC on the 100k subset.
- DeepFM has slightly worse LogLoss than FM, suggesting that the deep component brings limited additional calibration improvement on 100k data.

### 11.2 Real Criteo 500k Results

| Model | Feature Setting | AUC | LogLoss |
|---|---|---:|---:|
| LR | hashing + rare10 | 0.777510 | 0.470988 |
| FM | hashing + rare10 | 0.776468 | 0.470355 |
| DeepFM | hashing + rare10 | 0.780124 | 0.467327 |

Observations:

- DeepFM performs best on the 500k subset.
- Compared with LR, DeepFM improves both AUC and LogLoss.
- FM has slightly better LogLoss than LR but slightly lower AUC under the current configuration.
- The deep component becomes more useful as the data scale increases.

---

## 12. Offline Top-K Ranking

After training a CTR model, we can use it to score candidate ads/items and return Top-K results.

Run offline ranking:

```bash
python -m src.serving.rank_candidates \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --model_path reports/lr_hashing_65536_fe.joblib \
  --nrows 10000 \
  --top_k 20 \
  --output_path reports/ranking/top20_candidates.csv
```

Pipeline:

```text
candidate data
    ↓
load trained CTR model
    ↓
predict CTR
    ↓
sort by predicted CTR
    ↓
return Top-K candidates
```

Example output:

```text
rank  candidate_id    predicted_ctr  label
1     candidate_1030  0.989092       1
2     candidate_498   0.985816       1
3     candidate_5796  0.978238       1
```

In a real online ranking system, the label would not be available at serving time. Here it is kept only for offline inspection.

---

## 13. FastAPI Ranking Service

This project provides a FastAPI-based CTR ranking service.

The service loads a trained sklearn CTR pipeline and exposes a `/rank` endpoint.

### 13.1 Start API Service

```bash
uvicorn src.serving.api:app --reload --host 127.0.0.1 --port 8000
```

Expected output:

```text
Uvicorn running on http://127.0.0.1:8000
[Info] Model loaded from: reports/lr_hashing_65536_fe.joblib
Application startup complete.
```

### 13.2 Health Check

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "reports/lr_hashing_65536_fe.joblib"
}
```

### 13.3 API Request Format

POST request to:

```text
http://127.0.0.1:8000/rank
```

Example request:

```json
{
  "top_k": 3,
  "candidates": [
    {
      "candidate_id": "ad_001",
      "I1": 10,
      "I2": 5,
      "I3": 1,
      "C1": "abc",
      "C2": "mobile",
      "C3": "x1"
    },
    {
      "candidate_id": "ad_002",
      "I1": 1,
      "I2": 0,
      "I3": 3,
      "C1": "def",
      "C2": "pc",
      "C3": "x2"
    }
  ]
}
```

Missing numerical features are filled with `0.0`.

Missing categorical features are filled with:

```text
__MISSING__
```

### 13.4 Call API with Curl

```bash
curl -X POST "http://127.0.0.1:8000/rank" \
  -H "Content-Type: application/json" \
  --data-binary "@reports/ranking/sample_rank_request.json"
```

On Windows PowerShell:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/rank" `
  -H "Content-Type: application/json" `
  --data-binary "@reports/ranking/sample_rank_request.json"
```

### 13.5 FastAPI Docs

Open:

```text
http://127.0.0.1:8000/docs
```

You can test `/rank` interactively in the browser.

---

## 14. API Demo Automation

### 14.1 Build Sample Request from Real Data

```bash
python -m src.serving.build_rank_request \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 10000 \
  --sample_size 50 \
  --top_k 10 \
  --output_path reports/ranking/sample_rank_request_auto.json
```

### 14.2 Call Ranking API

Make sure the FastAPI service is running first.

```bash
python -m src.serving.api_client \
  --request_path reports/ranking/sample_rank_request_auto.json \
  --output_path reports/ranking/rank_response.json
```

### 14.3 One-Command PowerShell Demo

```powershell
.\scripts\run_api_demo.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then rerun:

```powershell
.\scripts\run_api_demo.ps1
```

---

## 15. Model Evolution

The project follows a typical CTR model evolution path:

```text
Logistic Regression
    ↓
Feature Hashing
    ↓
Rare Category Filtering
    ↓
Manual Cross Feature Analysis
    ↓
Factorization Machine
    ↓
DeepFM
    ↓
Top-K Ranking Service
```

### Why Logistic Regression?

LR is a strong and interpretable baseline for sparse CTR features.

### Why Feature Hashing?

CTR data contains many high-cardinality categorical features. Feature hashing avoids maintaining a huge vocabulary and supports unseen categories.

### Why Rare Category Filtering?

Many categorical values are extremely rare. Mapping them to `__RARE__` reduces overfitting and improves generalization.

### Why FM?

Manual cross features were not stable. FM automatically learns second-order interactions through embeddings.

### Why DeepFM?

DeepFM combines first-order, second-order, and high-order nonlinear feature interactions.

---

## 16. Key Technical Components

### 16.1 Robust Data Cleaning

Real Criteo data may contain:

```text
NaN
inf
-inf
negative values
extreme values
non-standard label column
```

The preprocessing module handles:

- `label` and `target`
- missing values
- infinite values
- extreme numerical values
- categorical missing values
- CSV and TXT formats

### 16.2 Feature Hashing

Categorical features are converted into tokens:

```text
C3=abc123
```

and mapped into fixed-size hashing buckets.

### 16.3 Rare Category Filtering

Low-frequency categories are mapped to:

```text
__RARE__
```

based only on training data to avoid validation leakage.

### 16.4 Experiment Logging

Every run is saved to:

```text
reports/metrics.csv
```

This enables systematic comparison across models and hyperparameters.

### 16.5 Ranking Service

The FastAPI service loads a trained model once at startup and reuses it for all ranking requests.

---

## 17. Important Notes

### 17.1 Data Is Not Uploaded

Raw data is ignored by `.gitignore`:

```text
data/raw/
data/processed/
```

Please download the dataset separately.

### 17.2 Model Files Are Not Uploaded

Trained models are ignored:

```text
*.joblib
*.pt
*.pkl
*.pth
```

To reproduce the ranking service, train the LR hashing model first.

### 17.3 API Currently Uses Sklearn Pipeline

The current FastAPI service uses the sklearn LR pipeline because it contains the full preprocessing pipeline:

```text
rare category filtering
feature hashing
logistic regression
```

FM and DeepFM serving can be added later by saving and restoring the corresponding feature engineering state.

---

## 18. Reproducing the Main Results

### 18.1 Train LR Baseline

```bash
python main.py \
  --data_path data/raw/criteo/Criteo_1M_with_nans.csv \
  --nrows 500000 \
  --model_type hashing \
  --n_hash_features 65536 \
  --min_category_freq 10 \
  --experiment_name criteo_1m_500k_lr_hash65536_rare10
```

### 18.2 Train FM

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

### 18.3 Train DeepFM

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

### 18.4 Compare Experiments

```bash
python -m src.evaluation.compare_experiments \
  --data_keyword Criteo_1M_with_nans.csv \
  --min_nrows 500000 \
  --report_path reports/model_comparison_criteo_500k.md
```

---

## 19. Future Work

Possible extensions:

- Serve DeepFM through FastAPI
- Add model calibration
- Add ranking metrics such as NDCG@K and MAP@K
- Add group-based ranking simulation by user/session/request
- Add recall stage simulation
- Add Docker deployment
- Add MLflow or Weights & Biases tracking
- Add feature store style design
- Add online A/B testing simulation
- Add GPU training support and larger-scale experiments

---

## 20. Summary

This project implements a complete CTR ranking pipeline for search, advertising, and recommendation scenarios.

It includes:

```text
real CTR data processing
feature hashing
rare category filtering
feature analysis
LR baseline
FM
DeepFM
experiment tracking
offline ranking
FastAPI online ranking service
API demo automation
```

The main experimental conclusion is:

```text
Rare category filtering improves sparse CTR baselines.
FM and DeepFM improve over LR by modeling feature interactions.
On the 500k real Criteo subset, DeepFM achieves the best overall performance.
```

The project demonstrates both modeling ability and engineering ability for search, advertising, and recommendation ranking systems.