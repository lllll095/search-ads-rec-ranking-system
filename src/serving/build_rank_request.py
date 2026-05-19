import argparse
import json
import os

import pandas as pd

from src.data.preprocess_criteo import (
    read_criteo_data,
    clean_criteo_data,
    get_feature_columns,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a sample ranking request JSON from Criteo data."
    )

    parser.add_argument(
        "--data_path",
        type=str,
        default="data/raw/criteo/Criteo_1M_with_nans.csv",
        help="Path to Criteo data.",
    )

    parser.add_argument(
        "--nrows",
        type=int,
        default=10000,
        help="Number of rows to read before sampling.",
    )

    parser.add_argument(
        "--sample_size",
        type=int,
        default=50,
        help="Number of candidate samples to include in the request.",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Top-K value used by the ranking API.",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default="reports/ranking/sample_rank_request_auto.json",
        help="Path to save the generated request JSON.",
    )

    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for candidate sampling.",
    )

    return parser.parse_args()


def dataframe_to_candidates(df: pd.DataFrame) -> list[dict]:
    """
    Convert a Criteo feature DataFrame into API candidate dictionaries.

    Each candidate contains:
        candidate_id
        I1-I13 numerical features
        C1-C26 categorical features

    The label column is not included because online ranking does not know labels.
    """
    numeric_cols, categorical_cols = get_feature_columns()
    feature_cols = numeric_cols + categorical_cols

    candidates = []

    for i, (_, row) in enumerate(df[feature_cols].iterrows()):
        candidate = {
            "candidate_id": f"candidate_{i}",
        }

        for col in feature_cols:
            value = row[col]

            if pd.isna(value):
                value = "__MISSING__" if col.startswith("C") else 0.0

            if col.startswith("I"):
                try:
                    candidate[col] = float(value)
                except (TypeError, ValueError):
                    candidate[col] = 0.0
            else:
                candidate[col] = str(value)

        candidates.append(candidate)

    return candidates


def build_rank_request(
    df: pd.DataFrame,
    sample_size: int,
    top_k: int,
    random_state: int,
) -> dict:
    """
    Build a complete request body for POST /rank.
    """
    if sample_size > len(df):
        sample_size = len(df)

    sampled_df = df.sample(
        n=sample_size,
        random_state=random_state,
    ).reset_index(drop=True)

    candidates = dataframe_to_candidates(sampled_df)

    request_body = {
        "top_k": top_k,
        "candidates": candidates,
    }

    return request_body


def save_json(data: dict, output_path: str):
    """
    Save dictionary as pretty JSON.
    """
    output_dir = os.path.dirname(output_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    args = parse_args()

    print("=" * 80)
    print("Build Ranking API Request")
    print("=" * 80)

    print(f"Data path    : {args.data_path}")
    print(f"Rows to read : {args.nrows}")
    print(f"Sample size  : {args.sample_size}")
    print(f"Top-K        : {args.top_k}")
    print(f"Output path  : {args.output_path}")

    print("\n[1] Loading data...")
    df = read_criteo_data(
        args.data_path,
        nrows=args.nrows,
        use_toy_if_missing=False,
    )
    print(f"Raw shape: {df.shape}")

    print("\n[2] Cleaning data...")
    df = clean_criteo_data(df)
    print(f"Cleaned shape: {df.shape}")

    print("\n[3] Building request body...")
    request_body = build_rank_request(
        df=df,
        sample_size=args.sample_size,
        top_k=args.top_k,
        random_state=args.random_state,
    )

    print(f"Number of candidates: {len(request_body['candidates'])}")

    print("\n[4] Saving request JSON...")
    save_json(request_body, args.output_path)

    print(f"Request JSON saved to: {args.output_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()