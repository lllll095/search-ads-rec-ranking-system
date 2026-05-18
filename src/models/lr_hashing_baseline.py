import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import FeatureHasher

from src.data.preprocess_criteo import get_feature_columns
from src.features.hash_features import CategoricalToDictTransformer


def build_lr_hashing_baseline(n_hash_features: int = 2 ** 18):
    """
    Build a Logistic Regression baseline with feature hashing.

    Numerical features:
        missing value filling + log1p transform + standardization

    Categorical features:
        categorical values -> feature tokens -> hashing trick

    Model:
        Logistic Regression

    Parameters
    ----------
    n_hash_features:
        The dimensionality of the hashed categorical feature space.
        Typical values: 2^18, 2^20, 2^22.
    """
    numeric_cols, categorical_cols = get_feature_columns()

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
            ("cat_hash", categorical_pipeline, categorical_cols),
        ],
        sparse_threshold=0.3,
    )

    model = LogisticRegression(
        max_iter=300,
        solver="saga",
        n_jobs=-1,
        verbose=0,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline