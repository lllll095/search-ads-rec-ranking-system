import argparse
import itertools
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.preprocess_criteo import (
    read_criteo_data,
    clean_criteo_data,
    get_feature_columns,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze categorical features for Criteo CTR data."
    )

    parser.add_argument(
        "--data_path",
        type=str,
        default="data/raw/criteo/Criteo_1M_with_nans.csv",
        help="Path to real Criteo CSV or TXT data.",
    )

    parser.add_argument(
        "--nrows",
        type=int,
        default=100000,
        help="Number of rows to analyze.",
    )

    parser.add_argument(
        "--min_category_freq",
        type=int,
        default=10,
        help="Frequency threshold used to define rare categories.",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Number of top rows to show in the Markdown report.",
    )

    parser.add_argument(
        "--max_pair_fields",
        type=int,
        default=8,
        help="Use top-N single fields to generate candidate cross pairs.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="reports/feature_analysis",
        help="Directory to save feature analysis reports.",
    )

    return parser.parse_args()


def safe_auc(y_true, score) -> float:
    """
    Compute AUC safely.

    If the score has only one unique value, AUC is undefined.
    In that case, return NaN.
    """
    if pd.Series(score).nunique(dropna=False) <= 1:
        return np.nan

    try:
        return roc_auc_score(y_true, score)
    except ValueError:
        return np.nan


def smoothed_target_encoding_score(
    y: pd.Series,
    feature: pd.Series,
    smoothing: float = 20.0,
) -> pd.Series:
    """
    Build a descriptive target-rate score for one categorical feature.

    This is not used for model training.
    It is only used to estimate whether a categorical field has CTR signal.

    For each category value v, compute:

        score(v) = (clicks(v) + smoothing * global_ctr)
                   / (count(v) + smoothing)

    This avoids extreme CTR estimates for very rare categories.
    """
    global_ctr = y.mean()

    stats = (
        pd.DataFrame({"feature": feature, "label": y})
        .groupby("feature")["label"]
        .agg(["count", "sum"])
    )

    stats["smoothed_ctr"] = (
        stats["sum"] + smoothing * global_ctr
    ) / (stats["count"] + smoothing)

    score = feature.map(stats["smoothed_ctr"]).fillna(global_ctr)

    return score


def weighted_ctr_std(
    y: pd.Series,
    feature: pd.Series,
    smoothing: float = 20.0,
) -> float:
    """
    Compute weighted standard deviation of category CTRs.

    A larger value means different categories in this field have more
    different click rates, which may indicate stronger predictive signal.
    """
    global_ctr = y.mean()

    stats = (
        pd.DataFrame({"feature": feature, "label": y})
        .groupby("feature")["label"]
        .agg(["count", "sum"])
    )

    stats["smoothed_ctr"] = (
        stats["sum"] + smoothing * global_ctr
    ) / (stats["count"] + smoothing)

    weights = stats["count"] / stats["count"].sum()
    mean_ctr = (weights * stats["smoothed_ctr"]).sum()

    variance = (weights * (stats["smoothed_ctr"] - mean_ctr) ** 2).sum()

    return float(np.sqrt(variance))


def summarize_single_categorical_feature(
    df: pd.DataFrame,
    col: str,
    min_category_freq: int,
) -> dict:
    """
    Summarize one categorical feature column.
    """
    y = df["label"]
    series = df[col].astype(str)

    value_counts = series.value_counts(dropna=False)

    n_samples = len(series)
    n_unique = value_counts.shape[0]

    missing_rate = (series == "__MISSING__").mean()

    rare_values = value_counts[value_counts < min_category_freq]
    rare_value_count = rare_values.shape[0]
    rare_sample_rate = series.isin(rare_values.index).mean()

    top_value = value_counts.index[0]
    top_value_count = int(value_counts.iloc[0])
    top_value_rate = top_value_count / n_samples

    score = smoothed_target_encoding_score(y, series)
    auc_proxy = safe_auc(y, score)

    ctr_std = weighted_ctr_std(y, series)

    return {
        "feature": col,
        "n_unique": int(n_unique),
        "missing_rate": float(missing_rate),
        "rare_value_count": int(rare_value_count),
        "rare_sample_rate": float(rare_sample_rate),
        "top_value": top_value,
        "top_value_count": top_value_count,
        "top_value_rate": float(top_value_rate),
        "ctr_auc_proxy": float(auc_proxy) if not pd.isna(auc_proxy) else np.nan,
        "weighted_ctr_std": float(ctr_std),
    }


def build_cross_feature(series_left: pd.Series, series_right: pd.Series) -> pd.Series:
    """
    Build a crossed categorical feature.
    """
    return series_left.astype(str) + "__X__" + series_right.astype(str)


def summarize_cross_pair(
    df: pd.DataFrame,
    left_col: str,
    right_col: str,
    min_category_freq: int,
) -> dict:
    """
    Summarize a candidate crossed categorical feature.
    """
    y = df["label"]

    cross_series = build_cross_feature(df[left_col], df[right_col])
    value_counts = cross_series.value_counts(dropna=False)

    n_samples = len(cross_series)
    n_unique = value_counts.shape[0]

    rare_values = value_counts[value_counts < min_category_freq]
    rare_value_count = rare_values.shape[0]
    rare_sample_rate = cross_series.isin(rare_values.index).mean()

    top_value = value_counts.index[0]
    top_value_count = int(value_counts.iloc[0])
    top_value_rate = top_value_count / n_samples

    score = smoothed_target_encoding_score(y, cross_series)
    auc_proxy = safe_auc(y, score)

    ctr_std = weighted_ctr_std(y, cross_series)

    return {
        "cross_pair": f"{left_col}:{right_col}",
        "left_feature": left_col,
        "right_feature": right_col,
        "n_unique": int(n_unique),
        "rare_value_count": int(rare_value_count),
        "rare_sample_rate": float(rare_sample_rate),
        "top_value": top_value,
        "top_value_count": top_value_count,
        "top_value_rate": float(top_value_rate),
        "ctr_auc_proxy": float(auc_proxy) if not pd.isna(auc_proxy) else np.nan,
        "weighted_ctr_std": float(ctr_std),
    }


def dataframe_to_markdown(df: pd.DataFrame, float_digits: int = 6) -> str:
    """
    Convert DataFrame to Markdown table without requiring tabulate.
    """
    if df.empty:
        return ""

    columns = list(df.columns)

    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"

    rows = []
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]

            if isinstance(value, float):
                value = f"{value:.{float_digits}f}"

            values.append(str(value))

        rows.append("| " + " | ".join(values) + " |")

    return "\n".join([header, separator] + rows)


def save_analysis_report(
    single_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    output_dir: str,
    top_k: int,
):
    """
    Save a Markdown report for categorical feature analysis.
    """
    os.makedirs(output_dir, exist_ok=True)

    report_path = os.path.join(output_dir, "categorical_feature_analysis.md")

    top_single_by_auc = single_df.sort_values(
        by="ctr_auc_proxy",
        ascending=False,
    ).head(top_k)

    top_single_by_cardinality = single_df.sort_values(
        by="n_unique",
        ascending=False,
    ).head(top_k)

    top_pairs_by_auc = pair_df.sort_values(
        by="ctr_auc_proxy",
        ascending=False,
    ).head(top_k)

    content = "# Categorical Feature Analysis Report\n\n"

    content += "## Top Single Categorical Features by CTR AUC Proxy\n\n"
    content += dataframe_to_markdown(top_single_by_auc)
    content += "\n\n"

    content += "## Top Single Categorical Features by Cardinality\n\n"
    content += dataframe_to_markdown(top_single_by_cardinality)
    content += "\n\n"

    content += "## Top Candidate Cross Pairs by CTR AUC Proxy\n\n"
    content += dataframe_to_markdown(top_pairs_by_auc)
    content += "\n\n"

    content += "## Notes\n\n"
    content += (
        "- `ctr_auc_proxy` is a descriptive target-rate AUC proxy. "
        "It is used only for feature analysis, not for model training.\n"
    )
    content += (
        "- A larger `n_unique` means the categorical field has higher cardinality.\n"
    )
    content += (
        "- A larger `rare_sample_rate` means more samples belong to low-frequency categories.\n"
    )
    content += (
        "- Candidate cross pairs should still be validated by actual model experiments.\n"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Markdown report saved to: {report_path}")


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print("Categorical Feature Analysis")
    print("=" * 80)

    print(f"Data path            : {args.data_path}")
    print(f"Rows to analyze      : {args.nrows}")
    print(f"Rare frequency       : {args.min_category_freq}")
    print(f"Output dir           : {args.output_dir}")

    print("\n[1] Loading data...")
    df = read_criteo_data(args.data_path, nrows=args.nrows)
    print(f"Raw shape: {df.shape}")

    print("\n[2] Cleaning data...")
    df = clean_criteo_data(df)
    print(f"Cleaned shape: {df.shape}")
    print(f"Click rate: {df['label'].mean():.6f}")

    _, categorical_cols = get_feature_columns()

    print("\n[3] Summarizing single categorical features...")
    single_rows = []
    for col in categorical_cols:
        row = summarize_single_categorical_feature(
            df=df,
            col=col,
            min_category_freq=args.min_category_freq,
        )
        single_rows.append(row)

    single_df = pd.DataFrame(single_rows)
    single_df = single_df.sort_values(
        by="ctr_auc_proxy",
        ascending=False,
    ).reset_index(drop=True)

    single_report_path = os.path.join(
        args.output_dir,
        "single_categorical_features.csv",
    )
    single_df.to_csv(single_report_path, index=False)
    print(f"Single feature report saved to: {single_report_path}")

    print("\nTop single features by ctr_auc_proxy:")
    print(single_df.head(args.top_k).to_string(index=False))

    print("\n[4] Building candidate cross pairs...")
    top_fields = (
        single_df.head(args.max_pair_fields)["feature"]
        .tolist()
    )

    print(f"Using top fields for pair search: {top_fields}")

    pair_rows = []
    for left_col, right_col in itertools.combinations(top_fields, 2):
        row = summarize_cross_pair(
            df=df,
            left_col=left_col,
            right_col=right_col,
            min_category_freq=args.min_category_freq,
        )
        pair_rows.append(row)

    pair_df = pd.DataFrame(pair_rows)

    if not pair_df.empty:
        pair_df = pair_df.sort_values(
            by="ctr_auc_proxy",
            ascending=False,
        ).reset_index(drop=True)

    pair_report_path = os.path.join(
        args.output_dir,
        "candidate_cross_pairs.csv",
    )
    pair_df.to_csv(pair_report_path, index=False)
    print(f"Candidate cross-pair report saved to: {pair_report_path}")

    print("\nTop candidate cross pairs by ctr_auc_proxy:")
    print(pair_df.head(args.top_k).to_string(index=False))

    print("\n[5] Saving Markdown report...")
    save_analysis_report(
        single_df=single_df,
        pair_df=pair_df,
        output_dir=args.output_dir,
        top_k=args.top_k,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()