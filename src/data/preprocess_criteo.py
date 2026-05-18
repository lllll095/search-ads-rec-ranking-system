import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


NUMERIC_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]
CRITEO_COLUMNS = ["label"] + NUMERIC_COLS + CATEGORICAL_COLS


def generate_toy_criteo_data(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a small Criteo-like toy dataset.

    This is only used when the real Criteo file is not available.
    It allows us to test the full CTR pipeline first.
    """
    rng = np.random.default_rng(random_state)

    data = {}

    # Binary click label will be generated later.
    for col in NUMERIC_COLS:
        data[col] = rng.exponential(scale=10.0, size=n_samples)

    for col in CATEGORICAL_COLS:
        vocab_size = rng.integers(20, 80)
        data[col] = rng.choice(
            [f"{col}_v{i}" for i in range(vocab_size)],
            size=n_samples,
            replace=True,
        )

    df = pd.DataFrame(data)

    # Create a synthetic CTR signal.
    score = (
        0.03 * df["I1"]
        - 0.02 * df["I2"]
        + 0.01 * df["I3"]
        + df["C1"].astype(str).str.endswith("1").astype(float) * 0.8
        + df["C2"].astype(str).str.endswith("3").astype(float) * 0.5
        - 1.0
    )

    prob = 1 / (1 + np.exp(-score))
    df.insert(0, "label", rng.binomial(1, prob))

    return df


def read_criteo_data(data_path: str, nrows: int | None = None) -> pd.DataFrame:
    """
    Read Criteo-format data.

    Expected format:
    label I1 I2 ... I13 C1 C2 ... C26

    The original Criteo dataset usually has no header and is tab-separated.
    """
    if not os.path.exists(data_path):
        print(f"[Warning] Data file not found: {data_path}")
        print("[Info] Generating toy Criteo-like data instead.")
        return generate_toy_criteo_data(n_samples=5000)

    df = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=CRITEO_COLUMNS,
        nrows=nrows,
    )

    return df


def clean_criteo_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning for CTR prediction.
    """
    df = df.copy()

    # Ensure label is integer.
    df["label"] = df["label"].astype(int)

    # Numerical features: fill missing values with 0.
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Categorical features: fill missing values with a special token.
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).fillna("__MISSING__")
        df[col] = df[col].replace("nan", "__MISSING__")

    return df


def split_train_valid(
    df: pd.DataFrame,
    valid_size: float = 0.2,
    random_state: int = 42,
):
    """
    Split data into train and validation sets.
    """
    train_df, valid_df = train_test_split(
        df,
        test_size=valid_size,
        random_state=random_state,
        stratify=df["label"],
    )

    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True)


def get_feature_columns():
    return NUMERIC_COLS, CATEGORICAL_COLS