import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import FeatureHasher

from src.data.preprocess_criteo import get_feature_columns
from src.features.hash_features import CategoricalToDictTransformer
from src.features.feature_engineering import (
    CTRFeatureEngineer,
    get_cross_feature_names,
)


def build_lr_hashing_baseline(
    n_hash_features: int = 2 ** 18,
    enable_feature_engineering: bool = False,
    min_category_freq: int = 1,
    cross_pairs=None,
):
    """
    Build a Logistic Regression baseline with feature hashing.

    Numerical features:
        missing value filling + log1p transform + standardization

    Categorical features:
        categorical values -> feature tokens -> hashing trick

    Optional feature engineering:
        rare category filtering + crossed categorical features
    """
    numeric_cols, categorical_cols = get_feature_columns()
    cross_pairs = cross_pairs or []

    if enable_feature_engineering:
        categorical_input_cols = categorical_cols + get_cross_feature_names(cross_pairs)
    else:
        categorical_input_cols = categorical_cols

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("to_dict", CategoricalToDictTransformer()),
            (
                "hasher",
                FeatureHasher(
                    n_features=n_hash_features,
                    input_type="dict",
                    alternate_sign=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat_hash", categorical_pipeline, categorical_input_cols),
        ],
        sparse_threshold=0.3,
    )

    model = LogisticRegression(
        max_iter=800,
        solver="saga",
        n_jobs=-1,
        verbose=0,
    )

    steps = []

    if enable_feature_engineering:
        steps.append(
            (
                "feature_engineer",
                CTRFeatureEngineer(
                    numeric_cols=numeric_cols,
                    categorical_cols=categorical_cols,
                    min_category_freq=min_category_freq,
                    cross_pairs=cross_pairs,
                ),
            )
        )

    steps.extend(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline = Pipeline(steps=steps)

    return pipeline