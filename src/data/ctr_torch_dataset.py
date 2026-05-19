import numpy as np
import pandas as pd
import torch
from sklearn.utils import murmurhash3_32
from torch.utils.data import Dataset


def safe_log1p_array(values: np.ndarray) -> np.ndarray:
    """
    Apply safe log1p transformation to numerical CTR features.
    """
    values = values.astype(np.float64)
    values = np.nan_to_num(values, nan=0.0, posinf=1e12, neginf=0.0)
    values = np.clip(values, 0.0, 1e12)
    values = np.log1p(values)
    return values.astype(np.float32)


def stable_hash_token(token: str, n_buckets: int) -> int:
    """
    Hash a string token into a stable integer bucket.

    We use murmurhash3_32 instead of Python's built-in hash(),
    because built-in hash() is randomized across processes.
    """
    return murmurhash3_32(token, seed=2026, positive=True) % n_buckets


def hash_categorical_dataframe(
    df: pd.DataFrame,
    categorical_cols: list[str],
    n_hash_features: int,
    offset: int,
) -> np.ndarray:
    """
    Convert categorical columns into hashed feature indices.

    Example:
        C3 = abc

    becomes:
        offset + hash("C3=abc") % n_hash_features
    """
    num_samples = len(df)

    cat_indices = np.zeros(
        (num_samples, len(categorical_cols)),
        dtype=np.int64,
    )

    for j, col in enumerate(categorical_cols):
        values = df[col].astype(str).fillna("__MISSING__")

        hashed_values = [
            offset + stable_hash_token(f"{col}={value}", n_hash_features)
            for value in values
        ]

        cat_indices[:, j] = np.asarray(hashed_values, dtype=np.int64)

    return cat_indices


def build_fm_feature_arrays(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    n_hash_features: int,
):
    """
    Convert a CTR DataFrame into FM input arrays.

    FM needs two arrays:

    feature_indices:
        Which feature appears in this sample.

    feature_values:
        The value of each feature.

    For numerical features:
        index = fixed feature id
        value = log1p-transformed numerical value

    For categorical features:
        index = hashed feature id
        value = 1.0
    """
    num_samples = len(df)
    num_numeric = len(numeric_cols)

    numeric_values = df[numeric_cols].to_numpy()
    numeric_values = safe_log1p_array(numeric_values)

    numeric_indices = np.tile(
        np.arange(num_numeric, dtype=np.int64),
        (num_samples, 1),
    )

    categorical_indices = hash_categorical_dataframe(
        df=df,
        categorical_cols=categorical_cols,
        n_hash_features=n_hash_features,
        offset=num_numeric,
    )

    categorical_values = np.ones(
        (num_samples, len(categorical_cols)),
        dtype=np.float32,
    )

    feature_indices = np.concatenate(
        [numeric_indices, categorical_indices],
        axis=1,
    )

    feature_values = np.concatenate(
        [numeric_values, categorical_values],
        axis=1,
    )

    labels = df["label"].to_numpy(dtype=np.float32)

    return feature_indices, feature_values, labels


class CTRFMDataset(Dataset):
    """
    PyTorch Dataset for FM training.

    Each sample returns:
        feature_indices
        feature_values
        label
    """

    def __init__(
        self,
        df: pd.DataFrame,
        numeric_cols: list[str],
        categorical_cols: list[str],
        n_hash_features: int,
    ):
        feature_indices, feature_values, labels = build_fm_feature_arrays(
            df=df,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            n_hash_features=n_hash_features,
        )

        self.feature_indices = torch.from_numpy(feature_indices).long()
        self.feature_values = torch.from_numpy(feature_values).float()
        self.labels = torch.from_numpy(labels).float()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "feature_indices": self.feature_indices[idx],
            "feature_values": self.feature_values[idx],
            "label": self.labels[idx],
        }