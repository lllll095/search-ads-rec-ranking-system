import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


NUMERIC_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]
CRITEO_COLUMNS = ["label"] + NUMERIC_COLS + CATEGORICAL_COLS


def generate_toy_criteo_data(
    n_samples: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate a small Criteo-like toy dataset.

    This is only used when the real Criteo file is missing
    and the user explicitly enables toy-data fallback.
    """
    rng = np.random.default_rng(random_state)

    data = {}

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


def read_criteo_data(
    data_path: str,
    nrows: int | None = None,
    use_toy_if_missing: bool = False,
) -> pd.DataFrame:
    """
    Read Criteo-format data.

    Supported formats
    -----------------
    1. Official Criteo txt format:
        label I1 I2 ... I13 C1 C2 ... C26
        tab-separated, usually without header.

    2. CSV format with label:
        label,I1,I2,...,I13,C1,C2,...,C26

    3. CSV format with target:
        target,I1,I2,...,I13,C1,C2,...,C26

    The final returned DataFrame always uses:
        label, I1-I13, C1-C26
    """
    if not os.path.exists(data_path):
        if use_toy_if_missing:
            print(f"[Warning] Data file not found: {data_path}")
            print("[Info] Generating toy Criteo-like data instead.")
            return generate_toy_criteo_data(n_samples=5000)

        raise FileNotFoundError(
            f"Data file not found: {data_path}\n"
            "Please check your data path, or run with --use_toy_if_missing "
            "if you only want to test the pipeline."
        )

    file_name = os.path.basename(data_path).lower()

    if file_name.endswith(".csv"):
        df = _read_criteo_csv(data_path, nrows=nrows)
    else:
        df = _read_criteo_txt(data_path, nrows=nrows)

    df = _normalize_criteo_columns(df)

    return df


def _read_criteo_txt(
    data_path: str,
    nrows: int | None = None,
) -> pd.DataFrame:
    """
    Read official Criteo txt data.

    Official Criteo data is usually tab-separated and has no header.
    """
    df = pd.read_csv(
        data_path,
        sep="\t",
        header=None,
        names=CRITEO_COLUMNS,
        nrows=nrows,
    )

    return df


def _read_criteo_csv(
    data_path: str,
    nrows: int | None = None,
) -> pd.DataFrame:
    """
    Read CSV version of Criteo data.

    The downloaded 1M Criteo dataset may use "target" instead of "label".
    Therefore, we first read the CSV using its own header and then normalize
    the column names in _normalize_criteo_columns().
    """
    df = pd.read_csv(
        data_path,
        nrows=nrows,
        low_memory=False,
    )

    return df


def _normalize_criteo_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize Criteo column names.

    The expected final columns are:
        label, I1-I13, C1-C26

    This function handles:
        1. "target" as the label column
        2. "Label" / "Target" with capital letters
        3. extra columns such as "Unnamed: 0"
        4. CSV files with exactly 40 columns but non-standard names
    """
    df = df.copy()

    # Convert all column names to stripped strings.
    df.columns = [str(col).strip() for col in df.columns]

    # Remove possible pandas index columns.
    unnamed_cols = [
        col for col in df.columns
        if str(col).lower().startswith("unnamed")
    ]

    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    # Handle common label names.
    rename_map = {}

    for col in df.columns:
        lower_col = str(col).lower()

        if lower_col == "target":
            rename_map[col] = "label"
        elif lower_col == "label":
            rename_map[col] = "label"

    if rename_map:
        df = df.rename(columns=rename_map)

    # If the file has exactly 40 columns but non-standard names,
    # force it into the standard Criteo schema by position.
    #
    # This handles cases like:
    #     target, int_1, int_2, ..., cat_1, cat_2, ...
    # or:
    #     target, 0, 1, 2, ...
    if len(df.columns) == len(CRITEO_COLUMNS):
        current_cols = list(df.columns)

        has_standard_cols = (
            "label" in current_cols
            and all(col in current_cols for col in NUMERIC_COLS)
            and all(col in current_cols for col in CATEGORICAL_COLS)
        )

        if not has_standard_cols:
            df.columns = CRITEO_COLUMNS

    # If after renaming we still do not have label,
    # but we have 40 columns, use position-based schema.
    if "label" not in df.columns and len(df.columns) == len(CRITEO_COLUMNS):
        df.columns = CRITEO_COLUMNS

    missing_cols = [col for col in CRITEO_COLUMNS if col not in df.columns]

    if missing_cols:
        raise ValueError(
            "The loaded data does not match the expected Criteo format.\n"
            f"Missing columns: {missing_cols}\n"
            f"Current columns: {list(df.columns)}\n"
            "Please inspect the CSV header and adapt the column mapping."
        )

    return df[CRITEO_COLUMNS]


def clean_criteo_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning for CTR prediction.

    Final output:
        label: integer 0/1
        I1-I13: numerical features with missing values filled by 0
        C1-C26: categorical features with missing values filled by __MISSING__
    """
    df = df.copy()

    # Convert label to numeric. If invalid rows exist, remove them.
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    invalid_label_count = df["label"].isna().sum()
    if invalid_label_count > 0:
        print(f"[Warning] Dropping {invalid_label_count} rows with invalid labels.")
        df = df.dropna(subset=["label"])

    df["label"] = df["label"].astype(int)

    # Keep only binary labels.
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    # Numerical features: convert to float and fill missing values.
    for col in NUMERIC_COLS:
        numeric_series = pd.to_numeric(df[col], errors="coerce")

    # Replace inf and -inf with NaN first.
        numeric_series = numeric_series.replace([np.inf, -np.inf], np.nan)

    # Criteo numerical features are usually non-negative count/statistical features.
    # Negative values are clipped to 0 before log transformation.
        numeric_series = numeric_series.clip(lower=0)

    # Extremely large values may break sklearn validation.
    # We clip them to a safe upper bound.
        numeric_series = numeric_series.clip(upper=1e12)

    # Fill remaining missing values.
        df[col] = numeric_series.fillna(0.0)

    # Categorical features: convert to string and fill missing values.
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str)
        df[col] = df[col].replace("nan", "__MISSING__")
        df[col] = df[col].replace("None", "__MISSING__")
        df[col] = df[col].fillna("__MISSING__")

    return df


def split_train_valid(
    df: pd.DataFrame,
    valid_size: float = 0.2,
    random_state: int = 42,
):
    """
    Split data into train and validation sets.

    We use stratified splitting so that train and validation sets
    have similar click rates.
    """
    train_df, valid_df = train_test_split(
        df,
        test_size=valid_size,
        random_state=random_state,
        stratify=df["label"],
    )

    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True)


def get_feature_columns():
    """
    Return numerical and categorical feature column names.
    """
    return NUMERIC_COLS, CATEGORICAL_COLS