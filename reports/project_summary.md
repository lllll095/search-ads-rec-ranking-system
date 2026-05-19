# Project Summary: CTR Prediction and Ranking System

## 1. Project Overview

This project implements an end-to-end CTR prediction and ranking system for search, advertising, and recommendation scenarios.

The goal is to simulate a simplified industrial ranking pipeline:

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

The project starts from a Logistic Regression baseline and gradually extends to feature hashing, rare category filtering, feature analysis, Factorization Machine, DeepFM, offline Top-K ranking, and an online FastAPI ranking service.

---

## 2. Business Motivation

In search, advertising, and recommendation systems, the ranking module usually needs to estimate how likely a user is to click each candidate item or ad.

This probability is called CTR:

```text
CTR = P(click = 1 | user, item/ad, context)
```

The predicted CTR can be used as a ranking score:

```text
score(candidate) = predicted CTR
```

The system then sorts all candidate ads/items by predicted CTR and returns the Top-K results.

This project focuses on the ranking stage of a search/ads/recommendation pipeline.

---

## 3. Dataset

The project uses a Criteo-style advertising click dataset.

Each sample contains:

```text
label or target:
    click label

I1-I13:
    numerical features

C1-C26:
    categorical features
```

The project supports both official Criteo TXT format and CSV format. It also handles real-world data issues such as missing values, infinite values, extreme numerical values, and non-standard label column names.

The raw dataset is not uploaded to GitHub. It should be downloaded separately and placed under:

```text
data/raw/criteo/
```

---

## 4. Data Processing

The preprocessing module handles:

1. Label normalization  
   The dataset may use either `label` or `target` as the click label.

2. Numerical feature cleaning  
   Numerical features are converted to float values. Missing values, infinities, negative values, and extreme values are handled before model training.

3. Categorical feature cleaning  
   Missing categorical values are mapped to:

```text
__MISSING__
```

4. Train-validation split  
   The data is split into training and validation sets with stratification on the click label.

This makes the pipeline robust to realistic noisy CTR data.

---

## 5. Feature Engineering

### 5.1 Feature Hashing

CTR data usually contains high-cardinality categorical features, such as user IDs, ad IDs, item IDs, campaign IDs, and context IDs.

Direct one-hot encoding can lead to extremely large feature spaces. Therefore, this project implements feature hashing.

Each categorical feature is converted into a token:

```text
C3=abc123
```

and mapped into a fixed-dimensional hashing space.

Advantages:

- No need to maintain a huge vocabulary
- Memory efficient
- Supports unseen categories
- Suitable for sparse CTR features

---

### 5.2 Rare Category Filtering

CTR data usually has a long-tail distribution. Many categorical values appear only a few times.

The project implements rare category filtering:

```text
low-frequency category → __RARE__
```

The rare-category statistics are learned only from the training set to avoid validation leakage.

In the experiments, rare category filtering significantly improved the Logistic Regression baseline.

---

### 5.3 Manual Cross Feature Analysis

Manual feature crossing was also tested. However, manually selected cross features did not consistently improve validation performance.

This suggests that naive feature crossing may introduce sparse noisy features and hash collisions, especially when crossed fields have high cardinality.

Therefore, the project further introduces FM and DeepFM to learn feature interactions automatically.

---

## 6. Models

### 6.1 Logistic Regression

Logistic Regression is used as the baseline model.

It learns first-order feature effects:

```text
bias + sum_i w_i x_i
```

It is simple, interpretable, and strong for sparse CTR features.

---

### 6.2 Factorization Machine

Factorization Machine learns second-order feature interactions automatically.

The FM prediction function is:

```text
y = bias
  + sum_i w_i x_i
  + 1/2 * sum_f [ (sum_i v_if x_i)^2 - sum_i (v_if x_i)^2 ]
```

Compared with manual cross features, FM can learn pairwise interactions more systematically through feature embeddings.

---

### 6.3 DeepFM

DeepFM combines three components:

```text
Linear part:
    first-order feature effects

FM part:
    second-order feature interactions

Deep part:
    high-order nonlinear feature interactions
```

The DeepFM model is used to capture more complex nonlinear patterns in sparse CTR data.

---

## 7. Experiment Tracking

Each training run is automatically recorded in:

```text
reports/metrics.csv
```

The logged information includes:

- experiment name
- model type
- hashing dimension
- embedding dimension
- hidden dimensions
- dropout
- rare category threshold
- data size
- train/validation sample sizes
- click rate
- AUC
- LogLoss
- model path
- timestamp

A comparison script aggregates all experiments and generates Markdown reports.

---

## 8. Main Results

### 8.1 Real Criteo 100k Subset

| Model | Feature Setting | AUC | LogLoss |
|---|---|---:|---:|
| LR | hashing + rare10 | 0.763289 | 0.458487 |
| FM | hashing + rare10 | 0.771264 | 0.446172 |
| DeepFM | hashing + rare10 | 0.772018 | 0.446883 |

Main observations:

- Rare category filtering improves the LR baseline.
- FM improves over LR by learning second-order feature interactions.
- DeepFM achieves the highest AUC on the 100k subset.
- FM has slightly better LogLoss than DeepFM on 100k data.

---

### 8.2 Real Criteo 500k Subset

| Model | Feature Setting | AUC | LogLoss |
|---|---|---:|---:|
| LR | hashing + rare10 | 0.777510 | 0.470988 |
| FM | hashing + rare10 | 0.776468 | 0.470355 |
| DeepFM | hashing + rare10 | 0.780124 | 0.467327 |

Main observations:

- DeepFM performs best on the 500k subset.
- Compared with LR, DeepFM improves both AUC and LogLoss.
- FM has slightly better LogLoss than LR but slightly lower AUC under the current configuration.
- The deep component becomes more useful as the data scale increases.

---

## 9. Ranking Pipeline

After training a CTR model, the project implements an offline Top-K ranking pipeline.

The ranking pipeline is:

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

This simulates the ranking stage of a search/ads/recommendation system.

---

## 10. FastAPI Ranking Service

The project also provides a FastAPI-based ranking service.

The service exposes:

```text
GET /health
POST /rank
```

The `/rank` endpoint receives a list of candidate ads/items with Criteo-style features and returns Top-K ranked candidates.

The online serving pipeline is:

```text
HTTP request
    ↓
candidate feature cleaning
    ↓
CTR model prediction
    ↓
Top-K sorting
    ↓
JSON response
```

This turns the offline CTR model into a minimal online ranking service.

---

## 11. Engineering Components

The project includes several engineering components:

- modular project structure
- reusable preprocessing modules
- sklearn pipeline for LR baseline
- PyTorch Dataset/DataLoader for FM and DeepFM
- experiment logging
- model comparison reports
- offline ranking script
- FastAPI ranking service
- API request builder
- API client
- PowerShell demo script

---

## 12. Key Learnings

This project demonstrates the following core ideas in search/ads/recommendation systems:

1. CTR prediction can be formulated as binary classification.
2. Sparse categorical features are central to CTR modeling.
3. Feature hashing is useful for high-cardinality features.
4. Rare category filtering can improve generalization.
5. Naive manual cross features may not improve performance.
6. FM can automatically learn second-order interactions.
7. DeepFM can capture higher-order nonlinear feature interactions.
8. Offline model training should be connected to online ranking service.
9. A complete ranking project should include modeling, evaluation, serving, and documentation.

---

## 13. Limitations

Current limitations:

- The dataset is anonymized, so field-level business interpretation is limited.
- The FastAPI service currently serves the sklearn LR pipeline.
- FM and DeepFM serving are not yet implemented.
- There is no real recall stage.
- There is no user/session-level ranking metric yet.
- There is no Docker deployment.
- There is no online A/B testing simulation.

---

## 14. Future Work

Possible future improvements:

- Serve DeepFM through FastAPI
- Add NDCG@K, MAP@K, and Precision@K
- Simulate request-level ranking groups
- Add recall-stage simulation
- Add model calibration
- Add Docker deployment
- Add MLflow or Weights & Biases tracking
- Add feature store style design
- Add GPU training and larger-scale experiments

---

## 15. Final Conclusion

This project implements a complete CTR prediction and ranking pipeline for search, advertising, and recommendation scenarios.

The project covers:

```text
real CTR data processing
feature hashing
rare category filtering
feature analysis
LR baseline
FM
DeepFM
experiment tracking
offline Top-K ranking
FastAPI online ranking service
API demo automation
```

The main experimental conclusion is:

```text
Rare category filtering improves sparse CTR baselines.
FM and DeepFM improve over LR by modeling feature interactions.
On the 500k real Criteo subset, DeepFM achieves the best overall performance.
```

The project demonstrates both modeling ability and engineering ability for CTR ranking systems.