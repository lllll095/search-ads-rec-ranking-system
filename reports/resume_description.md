# Resume Description: CTR Ranking System Project

## 1. English Resume Version

### Search / Ads / Recommendation CTR Ranking System

Built an end-to-end CTR prediction and ranking system for search, advertising, and recommendation scenarios using real Criteo-style click data. Implemented data preprocessing, feature hashing, rare category filtering, Logistic Regression baseline, Factorization Machine, DeepFM, experiment tracking, offline Top-K ranking, and a FastAPI-based ranking service.

Key contributions:

- Processed real Criteo-style CTR data with robust handling of missing values, infinities, extreme numerical values, and non-standard label columns.
- Implemented feature hashing for high-cardinality categorical features and rare category filtering for long-tail sparse features.
- Built and compared LR, FM, and DeepFM models using AUC and LogLoss.
- Designed experiment tracking to automatically save model configuration, data statistics, metrics, model paths, and timestamps.
- Implemented categorical feature analysis to study cardinality, rare sample rate, and CTR signal strength.
- Built an offline Top-K ranking pipeline that scores candidate ads/items by predicted CTR.
- Deployed a FastAPI `/rank` service to simulate online CTR-based ranking.
- Achieved the best performance with DeepFM on the 500k Criteo subset, reaching AUC 0.7801 and LogLoss 0.4673.

Tech stack:

```text
Python, pandas, scikit-learn, PyTorch, FastAPI, Feature Hashing, Logistic Regression, FM, DeepFM
```

---

## 2. Chinese Resume Version

### 搜广推 CTR 预估与排序系统

基于真实 Criteo 风格广告点击数据，构建了一个端到端的 CTR 预估与排序系统，覆盖数据清洗、特征工程、模型训练、实验追踪、离线 Top-K 排序以及 FastAPI 在线排序服务。

主要工作：

- 实现真实 CTR 数据预处理，支持缺失值、无穷值、极端数值、`label/target` 字段兼容等异常情况处理。
- 使用 feature hashing 处理高基数稀疏类别特征，并实现低频类别过滤以缓解长尾类别过拟合问题。
- 实现并对比 Logistic Regression、Factorization Machine、DeepFM 等 CTR 模型，使用 AUC 和 LogLoss 进行评估。
- 构建实验记录模块，自动保存模型配置、数据规模、点击率、AUC、LogLoss、模型路径和时间戳。
- 实现类别字段分析模块，统计类别基数、低频样本比例和平滑 CTR 信号，用于指导特征工程。
- 实现离线 Top-K 排序流程，根据 predicted CTR 对候选广告/商品进行排序。
- 使用 FastAPI 实现 `/rank` 在线排序接口，模拟搜广推精排服务。
- 在 500k 真实 Criteo 子集上，DeepFM 达到当前最佳效果，AUC 为 0.7801，LogLoss 为 0.4673。

技术栈：

```text
Python, pandas, scikit-learn, PyTorch, FastAPI, Feature Hashing, Logistic Regression, FM, DeepFM
```

---

## 3. Short Resume Bullet Version

### English

- Built an end-to-end CTR prediction and ranking system for search/ads/recommendation scenarios using real Criteo-style click data.
- Implemented feature hashing, rare category filtering, categorical feature analysis, LR baseline, FM, and DeepFM models.
- Designed experiment tracking and model comparison reports with AUC and LogLoss.
- Built an offline Top-K ranking pipeline and a FastAPI `/rank` service for CTR-based candidate ranking.
- Achieved AUC 0.7801 and LogLoss 0.4673 with DeepFM on a 500k real Criteo subset.

### Chinese

- 基于真实 Criteo 风格广告点击数据，构建端到端 CTR 预估与排序系统。
- 实现 feature hashing、低频类别过滤、类别字段分析、LR、FM、DeepFM 等模块。
- 构建实验记录与模型对比流程，支持 AUC、LogLoss 自动记录。
- 实现离线 Top-K 排序流程和 FastAPI `/rank` 在线排序服务。
- 在 500k 真实 Criteo 子集上，DeepFM 达到 AUC 0.7801、LogLoss 0.4673。

---

## 4. Interview Highlight Version

This project is valuable because it is not only a modeling experiment. It connects the full workflow:

```text
real CTR data
    ↓
feature engineering
    ↓
model training
    ↓
experiment tracking
    ↓
model comparison
    ↓
offline ranking
    ↓
online ranking API
```

The project demonstrates both modeling ability and engineering ability.

Modeling side:

```text
LR baseline
Feature Hashing
Rare Category Filtering
FM
DeepFM
AUC / LogLoss evaluation
```

Engineering side:

```text
modular code structure
experiment logging
FastAPI service
API client
Top-K ranking pipeline
project documentation
```

The main technical insight is:

```text
Rare category filtering improves sparse CTR baselines.
Manual cross features are not always useful for anonymized high-cardinality data.
FM and DeepFM provide a more systematic way to model feature interactions.
DeepFM performs best on the larger 500k data subset.
```