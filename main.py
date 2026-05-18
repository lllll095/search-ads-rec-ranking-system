import argparse
import joblib

from src.data.preprocess_criteo import (
    read_criteo_data,
    clean_criteo_data,
    split_train_valid,
    get_feature_columns,
)
from src.models.lr_baseline import build_lr_baseline
from src.models.lr_hashing_baseline import build_lr_hashing_baseline
from src.evaluation.metrics import evaluate_binary_classification
from src.utils.experiment_logger import save_experiment_result


def parse_cross_pairs(cross_pairs_text: str):
    """
    Parse cross feature pairs from command line text.

    Example
    -------
    Input:
        "C1:C2,C3:C4"

    Output:
        [("C1", "C2"), ("C3", "C4")]
    """
    if cross_pairs_text is None or cross_pairs_text.strip() == "":
        return []

    pairs = []

    for item in cross_pairs_text.split(","):
        item = item.strip()

        if not item:
            continue

        if ":" not in item:
            raise ValueError(
                f"Invalid cross pair: {item}. Expected format like C1:C2."
            )

        left_col, right_col = item.split(":", maxsplit=1)
        pairs.append((left_col.strip(), right_col.strip()))

    return pairs


def parse_args():
    parser = argparse.ArgumentParser(description="CTR Prediction Baseline")

    parser.add_argument(
        "--data_path",
        type=str,
        default="data/raw/criteo_sample.txt",
        help="Path to Criteo-format data file.",
    )

    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Number of rows to read. Use None to read all rows.",
    )

    parser.add_argument(
        "--valid_size",
        type=float,
        default=0.2,
        help="Validation set ratio.",
    )

    parser.add_argument(
        "--model_type",
        type=str,
        default="onehot",
        choices=["onehot", "hashing"],
        help="Model type: onehot or hashing.",
    )

    parser.add_argument(
        "--n_hash_features",
        type=int,
        default=2 ** 18,
        help="Number of hashing dimensions for categorical features.",
    )

    parser.add_argument(
        "--enable_feature_engineering",
        action="store_true",
        help="Whether to enable rare category filtering and cross features.",
    )

    parser.add_argument(
        "--min_category_freq",
        type=int,
        default=1,
        help="Minimum category frequency. Values below this threshold become __RARE__.",
    )

    parser.add_argument(
        "--cross_pairs",
        type=str,
        default="",
        help="Cross feature pairs, such as C1:C2,C3:C4.",
    )

    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Name of this experiment.",
    )

    parser.add_argument(
        "--metrics_path",
        type=str,
        default="reports/metrics.csv",
        help="Path to save experiment metrics.",
    )

    parser.add_argument(
        "--save_model_path",
        type=str,
        default=None,
        help="Path to save trained model.",
    )

    return parser.parse_args()


def should_use_feature_engineering(args, cross_pairs):
    """
    Decide whether feature engineering should be enabled.

    Feature engineering is enabled if:
        1. user explicitly passes --enable_feature_engineering
        2. min_category_freq > 1
        3. cross_pairs is non-empty
    """
    return (
        args.enable_feature_engineering
        or args.min_category_freq > 1
        or len(cross_pairs) > 0
    )


def build_model(args, cross_pairs, use_feature_engineering):
    """
    Build model according to model_type.
    """
    if args.model_type == "onehot":
        return build_lr_baseline(
            enable_feature_engineering=use_feature_engineering,
            min_category_freq=args.min_category_freq,
            cross_pairs=cross_pairs,
        )

    if args.model_type == "hashing":
        return build_lr_hashing_baseline(
            n_hash_features=args.n_hash_features,
            enable_feature_engineering=use_feature_engineering,
            min_category_freq=args.min_category_freq,
            cross_pairs=cross_pairs,
        )

    raise ValueError(f"Unknown model_type: {args.model_type}")


def get_default_model_path(args, use_feature_engineering):
    """
    Generate default model save path.
    """
    if args.save_model_path is not None:
        return args.save_model_path

    suffix = "_fe" if use_feature_engineering else ""

    if args.model_type == "onehot":
        return f"reports/lr_onehot_baseline{suffix}.joblib"

    if args.model_type == "hashing":
        return f"reports/lr_hashing_{args.n_hash_features}{suffix}.joblib"

    return "reports/model.joblib"


def get_experiment_name(args, use_feature_engineering):
    """
    Generate experiment name if the user does not provide one.
    """
    if args.experiment_name is not None:
        return args.experiment_name

    suffix = "_fe" if use_feature_engineering else ""

    if args.model_type == "onehot":
        return f"lr_onehot{suffix}"

    if args.model_type == "hashing":
        return f"lr_hashing_{args.n_hash_features}{suffix}"

    return "experiment"


def main():
    args = parse_args()

    cross_pairs = parse_cross_pairs(args.cross_pairs)
    use_feature_engineering = should_use_feature_engineering(args, cross_pairs)
    experiment_name = get_experiment_name(args, use_feature_engineering)

    print("=" * 80)
    print("CTR Prediction Baseline")
    print("=" * 80)

    print(f"Experiment name          : {experiment_name}")
    print(f"Model type               : {args.model_type}")
    print(f"Feature engineering      : {use_feature_engineering}")
    print(f"Minimum category freq    : {args.min_category_freq}")
    print(f"Cross feature pairs      : {cross_pairs}")

    print("\n[1] Loading data...")
    df = read_criteo_data(args.data_path, nrows=args.nrows)
    print(f"Raw data shape: {df.shape}")

    print("\n[2] Cleaning data...")
    df = clean_criteo_data(df)

    numeric_cols, categorical_cols = get_feature_columns()
    print(f"Numerical features       : {len(numeric_cols)}")
    print(f"Categorical features     : {len(categorical_cols)}")

    click_rate = df["label"].mean()
    print(f"Overall click rate       : {click_rate:.4f}")

    print("\n[3] Splitting train / validation data...")
    train_df, valid_df = split_train_valid(
        df,
        valid_size=args.valid_size,
    )

    X_train = train_df[numeric_cols + categorical_cols]
    y_train = train_df["label"]

    X_valid = valid_df[numeric_cols + categorical_cols]
    y_valid = valid_df["label"]

    print(f"Train shape: {X_train.shape}")
    print(f"Valid shape: {X_valid.shape}")

    print("\n[4] Building model...")
    model = build_model(args, cross_pairs, use_feature_engineering)

    if args.model_type == "hashing":
        print(f"Hashing dimensions       : {args.n_hash_features}")

    print("\n[5] Training model...")
    model.fit(X_train, y_train)

    print("\n[6] Evaluating model...")
    y_prob = model.predict_proba(X_valid)[:, 1]
    results = evaluate_binary_classification(y_valid, y_prob)

    print("\nValidation Results")
    print("-" * 80)
    print(f"AUC     : {results['auc']:.6f}")
    print(f"LogLoss : {results['logloss']:.6f}")

    print("\n[7] Saving model...")
    save_model_path = get_default_model_path(args, use_feature_engineering)
    joblib.dump(model, save_model_path)
    print(f"Model saved to: {save_model_path}")

    print("\n[8] Saving experiment result...")
    experiment_result = {
        "experiment_name": experiment_name,
        "model_type": args.model_type,
        "n_hash_features": args.n_hash_features if args.model_type == "hashing" else None,
        "enable_feature_engineering": use_feature_engineering,
        "min_category_freq": args.min_category_freq,
        "cross_pairs": args.cross_pairs,
        "nrows": args.nrows,
        "valid_ratio": args.valid_size,
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "num_numeric_features": len(numeric_cols),
        "num_categorical_features": len(categorical_cols),
        "click_rate": click_rate,
        "auc": results["auc"],
        "logloss": results["logloss"],
        "data_path": args.data_path,
        "model_path": save_model_path,
    }

    all_results = save_experiment_result(
        experiment_result,
        metrics_path=args.metrics_path,
    )

    print(f"Experiment result saved to: {args.metrics_path}")
    print(f"Total saved experiments   : {len(all_results)}")

    print("\nDone.")


if __name__ == "__main__":
    main()