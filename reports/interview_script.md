# Interview Script: CTR Prediction and Ranking System

## 1. One-Minute Project Introduction

This project is an end-to-end CTR prediction and ranking system for search, advertising, and recommendation scenarios.

I used a Criteo-style advertising click dataset and built a pipeline that includes data preprocessing, feature hashing, rare category filtering, Logistic Regression baseline, Factorization Machine, DeepFM, experiment tracking, offline Top-K ranking, and a FastAPI-based online ranking service.

The main goal is to simulate the ranking stage in a real search/ads/recommendation system, where the model predicts the click-through rate of each candidate ad or item and ranks candidates by predicted CTR.

The final system supports both offline model experiments and an online `/rank` API service.

---

## 2. Chinese Version: 项目一分钟介绍

这个项目是一个面向搜广推场景的 CTR 预估与排序系统。

我使用 Criteo 风格的广告点击数据，从最基础的 Logistic Regression baseline 开始，逐步加入 feature hashing、低频类别过滤、类别字段分析、FM、DeepFM、实验记录、离线 Top-K 排序，以及 FastAPI 在线排序服务。

这个项目模拟的是搜广推系统中的精排阶段：给定一批候选广告或商品，模型预测每个候选的点击概率，然后按照 predicted CTR 从高到低排序，返回 Top-K 结果。

最终项目不仅包含离线训练和模型对比，也包含一个可以调用的 `/rank` 在线排序接口。

---

## 3. Project Motivation

In search, advertising, and recommendation systems, the ranking module needs to decide which candidate items should be shown first.

A common approach is to estimate CTR:

```text
P(click = 1 | features)
```

Then we use the predicted CTR as a ranking score:

```text
score(candidate) = predicted CTR
```

This project focuses on building such a CTR prediction and ranking pipeline.

---

## 4. Why Use Criteo Data?

Criteo-style data is widely used for CTR prediction experiments.

It contains:

```text
I1-I13:
    numerical features

C1-C26:
    categorical features

label / target:
    click label
```

This format is close to real advertising click logs, where most important signals are sparse categorical features.

---

## 5. Data Processing Explanation

The raw data contains missing values, categorical values, and sometimes abnormal numerical values.

I implemented a preprocessing module that handles:

- `label` and `target` column names
- missing numerical values
- missing categorical values
- infinite numerical values
- extreme numerical values
- CSV and TXT formats

For numerical features, I convert values to numeric format, remove infinities, clip extreme values, and fill missing values.

For categorical features, I convert values to strings and fill missing values with:

```text
__MISSING__
```

This makes the pipeline more robust for real CTR data.

---

## 6. Why Feature Hashing?

CTR data usually contains high-cardinality categorical features.

For example, in real systems we may have:

```text
user_id
ad_id
item_id
campaign_id
city_id
device_id
query_id
```

If we use one-hot encoding directly, the feature space can become extremely large.

Feature hashing solves this by mapping each categorical token into a fixed-size hash space.

For example:

```text
C3=abc123 → hash bucket
```

The advantages are:

- fixed feature dimension
- no need to store a huge vocabulary
- supports unseen categories
- suitable for sparse CTR data

---

## 7. Why Rare Category Filtering?

CTR categorical features usually follow a long-tail distribution.

Many categories appear only once or a few times. If we assign an independent feature to every rare category, the model may overfit.

So I implemented rare category filtering:

```text
low-frequency category → __RARE__
```

The frequency statistics are learned only from the training set, not from the validation set, to avoid data leakage.

In my experiments, rare category filtering significantly improved the LR baseline.

---

## 8. Why Manual Cross Features Did Not Work Well

I also tested manual feature crosses.

For example:

```text
C3:C15
C12:C15
C21:C15
```

However, the validation performance did not consistently improve.

The reason is that Criteo fields are anonymized and many cross features become extremely sparse. High-cardinality feature crossing may introduce noise and hash collisions.

This motivated me to use FM and DeepFM to learn feature interactions automatically.

---

## 9. Logistic Regression Baseline

The first model is Logistic Regression.

It learns first-order effects:

```text
bias + sum_i w_i x_i
```

LR is simple, interpretable, and strong for sparse CTR features.

It serves as the baseline for all later models.

In my project, the LR baseline uses:

```text
feature hashing
rare category filtering
AUC and LogLoss evaluation
```

---

## 10. Factorization Machine

FM is introduced to automatically learn second-order feature interactions.

The FM model includes:

```text
linear term
+
embedding-based pairwise interaction term
```

The key idea is that each feature has an embedding vector, and the interaction between two features is modeled by the inner product of their embeddings.

This allows FM to model interactions without manually specifying cross features.

In the 100k Criteo experiment, FM improved over LR, showing that automatic second-order interaction modeling is useful for sparse CTR prediction.

---

## 11. DeepFM

DeepFM combines three parts:

```text
Linear part:
    first-order feature effects

FM part:
    second-order interactions

Deep part:
    high-order nonlinear interactions
```

The FM part learns low-order interactions, while the DNN part learns more complex high-order feature combinations.

In my 500k Criteo experiment, DeepFM achieved the best overall performance.

This suggests that the deep component becomes more useful as the data scale increases.

---

## 12. Experiment Results

On the 100k real Criteo subset:

| Model | AUC | LogLoss |
|---|---:|---:|
| LR + hashing + rare10 | 0.763289 | 0.458487 |
| FM + hashing + rare10 | 0.771264 | 0.446172 |
| DeepFM + hashing + rare10 | 0.772018 | 0.446883 |

On the 500k real Criteo subset:

| Model | AUC | LogLoss |
|---|---:|---:|
| LR + hashing + rare10 | 0.777510 | 0.470988 |
| FM + hashing + rare10 | 0.776468 | 0.470355 |
| DeepFM + hashing + rare10 | 0.780124 | 0.467327 |

The main conclusion is:

```text
rare category filtering improves LR;
FM and DeepFM improve interaction modeling;
DeepFM performs best on the 500k subset.
```

---

## 13. Why AUC and LogLoss?

I used AUC and LogLoss as evaluation metrics.

AUC measures ranking ability. It reflects whether clicked samples are ranked higher than non-clicked samples.

LogLoss measures probability quality. It penalizes confident but wrong predictions.

In CTR prediction, both are important:

```text
AUC:
    ranking quality

LogLoss:
    probability calibration
```

---

## 14. Offline Ranking Pipeline

After model training, I implemented an offline Top-K ranking pipeline.

The pipeline is:

```text
load candidate data
    ↓
load trained CTR model
    ↓
predict CTR
    ↓
sort by predicted CTR
    ↓
return Top-K candidates
```

This simulates the ranking stage in a search/ads/recommendation system.

Even though Criteo data is anonymized and does not contain real ad IDs, I generated candidate IDs to demonstrate the ranking process.

---

## 15. FastAPI Ranking Service

I also implemented a FastAPI service.

The service exposes:

```text
GET /health
POST /rank
```

The `/rank` endpoint receives a list of candidate ads/items with Criteo-style features, predicts CTR for each candidate, and returns Top-K ranked results.

This turns the offline model into a minimal online ranking service.

The serving pipeline is:

```text
HTTP request
    ↓
feature cleaning
    ↓
CTR prediction
    ↓
Top-K sorting
    ↓
JSON response
```

---

## 16. Why the API Currently Uses LR Instead of DeepFM

Although DeepFM achieved the best result on the 500k subset, the current FastAPI service uses the sklearn LR pipeline.

The reason is that the sklearn pipeline already saves the complete preprocessing logic, including:

```text
rare category filtering
feature hashing
logistic regression
```

FM and DeepFM serving would require saving and restoring the feature engineering state and PyTorch model checkpoint consistently.

This can be added as future work.

---

## 17. Project Engineering Highlights

This project is not just a modeling experiment. It also includes engineering components:

- modular source code structure
- robust preprocessing
- sklearn pipeline
- PyTorch FM and DeepFM models
- experiment logging
- model comparison reports
- feature analysis reports
- offline ranking script
- FastAPI ranking service
- request builder
- API client
- demo script

This makes the project closer to a real machine learning engineering workflow.

---

## 18. Possible Interview Questions and Answers

### Q1: What problem does this project solve?

This project solves CTR prediction and candidate ranking for search, advertising, and recommendation scenarios. Given candidate ads or items, the system predicts the click probability and ranks candidates by predicted CTR.

---

### Q2: Why did you use feature hashing?

Because CTR data contains many high-cardinality sparse categorical features. Feature hashing maps categorical tokens into a fixed-dimensional space and avoids maintaining a huge vocabulary.

---

### Q3: Why did rare category filtering help?

Many categorical values appear very rarely. Modeling them independently can cause overfitting. Mapping low-frequency categories to `__RARE__` reduces noise and improves generalization.

---

### Q4: Why did manual cross features not improve much?

The Criteo fields are anonymized and many crossed features are extremely sparse. Naive crossing may introduce noisy sparse tokens and hash collisions, so the validation performance did not consistently improve.

---

### Q5: Why use FM?

FM automatically learns second-order feature interactions through embeddings. It is more systematic than manually selecting cross features.

---

### Q6: Why use DeepFM?

DeepFM combines linear effects, FM second-order interactions, and DNN high-order nonlinear interactions. It can capture more complex patterns in CTR data.

---

### Q7: Why does DeepFM perform better on 500k data?

The deep component needs more data to learn useful nonlinear patterns. On the 500k subset, DeepFM achieved the best AUC and LogLoss, showing that high-order interactions become more useful with larger training data.

---

### Q8: Why do you use both AUC and LogLoss?

AUC measures ranking quality, while LogLoss measures probability quality. CTR systems care about both ranking order and calibrated probability estimates.

---

### Q9: What is the role of the FastAPI service?

The FastAPI service simulates online ranking. It receives candidate features, predicts CTR scores, sorts candidates, and returns Top-K results.

---

### Q10: What would you improve next?

I would add DeepFM serving, ranking metrics such as NDCG@K, request-level ranking simulation, Docker deployment, and MLflow-based experiment tracking.

---

## 19. Two-Minute Interview Answer

This project is an end-to-end CTR prediction and ranking system for search, advertising, and recommendation scenarios.

I used a Criteo-style advertising click dataset. The task is binary click prediction, where the model estimates the probability that a candidate ad or item will be clicked. This predicted CTR is then used as the ranking score.

I first built a Logistic Regression baseline with feature hashing, because CTR data contains many high-cardinality categorical features. I also implemented rare category filtering to handle long-tail categorical values. On the real Criteo data, rare category filtering significantly improved the LR baseline.

Then I analyzed categorical fields and tried manual feature crossing. However, manual cross features did not consistently improve validation performance, mainly because the crossed features were very sparse and the Criteo fields are anonymized.

To learn feature interactions more systematically, I implemented Factorization Machine and DeepFM using PyTorch. FM learns second-order interactions through embeddings, while DeepFM combines linear terms, FM interactions, and a deep neural network for high-order nonlinear interactions. On the 500k real Criteo subset, DeepFM achieved the best performance.

Finally, I implemented an offline Top-K ranking pipeline and a FastAPI online ranking service. The service exposes a `/rank` endpoint, which receives candidate features, predicts CTR scores, and returns Top-K ranked candidates.

Overall, this project covers the complete workflow from data processing, feature engineering, model training, experiment tracking, model comparison, to online ranking service.

---

## 20. Chinese Two-Minute Interview Answer

这个项目是一个面向搜广推场景的 CTR 预估与排序系统。

我使用的是 Criteo 风格的广告点击数据，任务是预测某个候选广告或商品是否会被点击。模型输出的是 predicted CTR，也就是点击概率，然后系统按照 predicted CTR 对候选集进行排序，返回 Top-K 结果。

我首先实现了 Logistic Regression baseline。由于 CTR 数据里有大量高基数类别特征，比如用户、广告、上下文等匿名字段，所以我使用 feature hashing 来处理稀疏类别特征。同时，我加入了低频类别过滤，把训练集中出现次数较少的类别映射为 `__RARE__`，以降低长尾类别带来的过拟合风险。实验中，低频类别过滤明显提升了 LR baseline。

之后我做了类别字段分析，并尝试人工交叉特征。但是手动交叉特征没有稳定提升效果，主要原因是 Criteo 字段是匿名的，而且交叉后的特征非常稀疏，容易引入噪声和 hash collision。

因此我进一步实现了 FM 和 DeepFM。FM 通过 embedding 内积自动学习二阶特征交互，DeepFM 则同时包含 linear 部分、FM 部分和 deep neural network 部分，可以学习更高阶的非线性交互。在 500k 真实 Criteo 数据上，DeepFM 达到了最好的 AUC 和 LogLoss。

最后，我还实现了离线 Top-K ranking pipeline 和 FastAPI 在线排序服务。服务提供 `/rank` 接口，输入一批候选样本，输出按照 predicted CTR 排序后的 Top-K 结果。

所以这个项目不仅包括模型训练和评估，也包括实验管理、排序逻辑和在线服务，比较完整地模拟了一个搜广推精排系统。