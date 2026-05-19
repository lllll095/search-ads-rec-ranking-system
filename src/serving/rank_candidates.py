import argparse
import os

import joblib
import pandas as pd

from src.data.preprocess_criteo import (
    read_criteo_data,
    clean_criteo_data,
    get_feature_columns,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rank candidate ads/items by predicted CTR."
    )

    parser.add_argument(
        "--data_path",
        type=str,
        default="data/raw/criteo/Criteo_1M_with_nans.csv",
        help="Path to candidate data in Criteo format.",
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default="reports/lr_hashing_65536_fe.joblib",
        help="Path to a trained sklearn CTR model pipeline.",
    )

    parser.add_argument(
        "--nrows",
        type=int,
        default=10000,
        help="Number of candidate rows to read.",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Number of top-ranked candidates to output.",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default="reports/ranking/topk_candidates.csv",
        help="Path to save ranked Top-K candidates.",
    )

    parser.add_argument(
        "--score_column",
        type=str,
        default="predicted_ctr",
        help="Column name for predicted CTR score.",
    )

    return parser.parse_args()


def load_model(model_path: str):
    """
    Load a trained sklearn CTR model pipeline.

    The loaded object should support:
        model.predict_proba(X)[:, 1]
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please train an LR hashing model first, or check the model path."
        )

    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The loaded model does not support predict_proba(). "
            "This ranking script currently expects a sklearn classifier pipeline."
        )

    return model


def build_candidate_ids(df: pd.DataFrame) -> pd.Series:
    """
    Build candidate IDs for demonstration.

    In a real advertising or recommendation system, each row would have
    an ad_id, item_id, document_id, or creative_id.

    Since the Criteo dataset is anonymized, we create synthetic candidate IDs.
    """
    return pd.Series(
        [f"candidate_{i}" for i in range(len(df))],
        index=df.index,
    )


def score_candidates(
    model,
    candidate_df: pd.DataFrame,
    score_column: str = "predicted_ctr",
) -> pd.DataFrame:
    """
    Score candidates using the trained CTR model.

    Parameters
    ----------
    model:
        A trained sklearn pipeline.

    candidate_df:
        Cleaned candidate DataFrame with Criteo feature columns.

    score_column:
        Name of the predicted CTR column.

    Returns
    -------
    scored_df:
        Candidate DataFrame with an additional predicted CTR column.
    """
    numeric_cols, categorical_cols = get_feature_columns()
    feature_cols = numeric_cols + categorical_cols

    X = candidate_df[feature_cols]

    predicted_ctr = model.predict_proba(X)[:, 1]

    scored_df = candidate_df.copy()
    scored_df["candidate_id"] = build_candidate_ids(scored_df)
    scored_df[score_column] = predicted_ctr

    return scored_df


def rank_top_k(
    scored_df: pd.DataFrame,
    top_k: int,
    score_column: str = "predicted_ctr",
) -> pd.DataFrame:
    """
    Rank candidates by predicted CTR and return Top-K results.
    """
    ranked_df = scored_df.sort_values(
        by=score_column,
        ascending=False,
    ).reset_index(drop=True)

    ranked_df.insert(0, "rank", range(1, len(ranked_df) + 1))

    return ranked_df.head(top_k)


def save_topk(topk_df: pd.DataFrame, output_path: str):
    """
    Save Top-K ranking results to CSV.
    """
    output_dir = os.path.dirname(output_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    topk_df.to_csv(output_path, index=False)


def main():
    args = parse_args()

    print("=" * 80)
    print("Offline CTR Ranking Pipeline")
    print("=" * 80)

    print(f"Data path     : {args.data_path}")
    print(f"Model path    : {args.model_path}")
    print(f"Rows to score : {args.nrows}")
    print(f"Top-K         : {args.top_k}")
    print(f"Output path   : {args.output_path}")

    print("\n[1] Loading model...")
    model = load_model(args.model_path)

    print("\n[2] Loading candidate data...")
    df = read_criteo_data(
        args.data_path,
        nrows=args.nrows,
        use_toy_if_missing=False,
    )

    print(f"Raw candidate shape: {df.shape}")

    print("\n[3] Cleaning candidate data...")
    df = clean_criteo_data(df)

    print(f"Cleaned candidate shape: {df.shape}")

    print("\n[4] Scoring candidates...")
    scored_df = score_candidates(
        model=model,
        candidate_df=df,
        score_column=args.score_column,
    )

    print("\n[5] Ranking candidates...")
    topk_df = rank_top_k(
        scored_df=scored_df,
        top_k=args.top_k,
        score_column=args.score_column,
    )

    display_cols = [
        "rank",
        "candidate_id",
        args.score_column,
        "label",
    ]

    print("\nTop-K Ranking Results")
    print("-" * 80)
    print(topk_df[display_cols].to_string(index=False))

    print("\n[6] Saving Top-K results...")
    save_topk(topk_df, args.output_path)

    print(f"Top-K results saved to: {args.output_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()