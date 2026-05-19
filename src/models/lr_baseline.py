import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from src.data.preprocess_criteo import get_feature_columns
from src.features.feature_engineering import (
    CTRFeatureEngineer,
    get_cross_feature_names,
)


def build_lr_baseline(
    enable_feature_engineering: bool = False,
    min_category_freq: int = 1,
    cross_pairs=None,
):
    """
    Build a Logistic Regression baseline for CTR prediction.

    Numerical features:
        missing value filling + log1p transform + standardization

    Categorical features:
        missing value filling + one-hot encoding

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
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_input_cols),
        ]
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