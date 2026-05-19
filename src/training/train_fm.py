import argparse
import os
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader

from src.data.ctr_torch_dataset import CTRFMDataset
from src.data.preprocess_criteo import (
    clean_criteo_data,
    get_feature_columns,
    read_criteo_data,
    split_train_valid,
)
from src.features.feature_engineering import (
    CTRFeatureEngineer,
    get_cross_feature_names,
)
from src.models.fm_model import FactorizationMachine
from src.utils.experiment_logger import save_experiment_result


def parse_cross_pairs(cross_pairs_text: str):
    """
    Parse cross feature pairs from command line text.

    Example
    -------
    Input:
        "C3:C15,C12:C15"

    Output:
        [("C3", "C15"), ("C12", "C15")]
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
                f"Invalid cross pair: {item}. Expected format like C3:C15."
            )

        left_col, right_col = item.split(":", maxsplit=1)
        pairs.append((left_col.strip(), right_col.strip()))

    return pairs


def set_seed(seed: int):
    """
    Set random seeds for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Factorization Machine for CTR prediction."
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
        default=100000,
        help="Number of rows to read.",
    )

    parser.add_argument(
        "--valid_size",
        type=float,
        default=0.2,
        help="Validation set ratio.",
    )

    parser.add_argument(
        "--n_hash_features",
        type=int,
        default=65536,
        help="Number of hashing buckets for categorical features.",
    )

    parser.add_argument(
        "--embed_dim",
        type=int,
        default=8,
        help="FM embedding dimension.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=2048,
        help="Training batch size.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs.",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate.",
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-6,
        help="Weight decay for AdamW optimizer.",
    )

    parser.add_argument(
        "--min_category_freq",
        type=int,
        default=10,
        help="Rare category threshold.",
    )

    parser.add_argument(
        "--cross_pairs",
        type=str,
        default="",
        help="Optional cross feature pairs, such as C3:C15,C12:C15.",
    )

    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment name.",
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
        help="Path to save FM model.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed.",
    )

    return parser.parse_args()


def should_use_feature_engineering(args, cross_pairs):
    """
    Decide whether to use the existing CTRFeatureEngineer.
    """
    return args.min_category_freq > 1 or len(cross_pairs) > 0


def prepare_features(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    min_category_freq: int,
    cross_pairs,
    use_feature_engineering: bool,
):
    """
    Apply rare category filtering and optional cross features.

    Important:
        The feature engineer is fitted only on training data.
        The validation data is transformed using training statistics.
    """
    if not use_feature_engineering:
        train_features = train_df[["label"] + numeric_cols + categorical_cols].copy()
        valid_features = valid_df[["label"] + numeric_cols + categorical_cols].copy()

        return train_features, valid_features, categorical_cols

    feature_engineer = CTRFeatureEngineer(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        min_category_freq=min_category_freq,
        cross_pairs=cross_pairs,
    )

    X_train = train_df[numeric_cols + categorical_cols]
    X_valid = valid_df[numeric_cols + categorical_cols]

    train_features = feature_engineer.fit_transform(X_train)
    valid_features = feature_engineer.transform(X_valid)

    train_features["label"] = train_df["label"].values
    valid_features["label"] = valid_df["label"].values

    categorical_output_cols = categorical_cols + get_cross_feature_names(cross_pairs)

    return train_features, valid_features, categorical_output_cols


def evaluate_model(
    model,
    data_loader,
    device,
):
    """
    Evaluate FM model on a validation set.
    """
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            feature_indices = batch["feature_indices"].to(device)
            feature_values = batch["feature_values"].to(device)
            labels = batch["label"].to(device)

            logits = model(feature_indices, feature_values)
            probs = torch.sigmoid(logits)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)

    y_prob = np.clip(y_prob, 1e-7, 1 - 1e-7)

    results = {
        "auc": roc_auc_score(y_true, y_prob),
        "logloss": log_loss(y_true, y_prob),
    }

    return results


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    criterion,
    device,
):
    """
    Train FM for one epoch.
    """
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch in data_loader:
        feature_indices = batch["feature_indices"].to(device)
        feature_values = batch["feature_values"].to(device)
        labels = batch["label"].to(device)

        logits = model(feature_indices, feature_values)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def get_default_experiment_name(args, use_feature_engineering):
    if args.experiment_name is not None:
        return args.experiment_name

    suffix = "_fe" if use_feature_engineering else ""

    return (
        f"fm_hash{args.n_hash_features}"
        f"_emb{args.embed_dim}"
        f"_rare{args.min_category_freq}"
        f"{suffix}"
    )


def get_default_model_path(args, experiment_name):
    if args.save_model_path is not None:
        return args.save_model_path

    os.makedirs("reports", exist_ok=True)

    return f"reports/{experiment_name}.pt"


def main():
    args = parse_args()
    set_seed(args.seed)

    cross_pairs = parse_cross_pairs(args.cross_pairs)
    use_feature_engineering = should_use_feature_engineering(args, cross_pairs)
    experiment_name = get_default_experiment_name(args, use_feature_engineering)
    save_model_path = get_default_model_path(args, experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("Factorization Machine Training")
    print("=" * 80)

    print(f"Experiment name      : {experiment_name}")
    print(f"Device               : {device}")
    print(f"Data path            : {args.data_path}")
    print(f"Rows                 : {args.nrows}")
    print(f"Hash features        : {args.n_hash_features}")
    print(f"Embedding dim        : {args.embed_dim}")
    print(f"Batch size           : {args.batch_size}")
    print(f"Epochs               : {args.epochs}")
    print(f"Learning rate        : {args.lr}")
    print(f"Weight decay         : {args.weight_decay}")
    print(f"Min category freq    : {args.min_category_freq}")
    print(f"Cross pairs          : {cross_pairs}")
    print(f"Feature engineering  : {use_feature_engineering}")

    print("\n[1] Loading data...")
    df = read_criteo_data(args.data_path, nrows=args.nrows)
    print(f"Raw shape: {df.shape}")

    print("\n[2] Cleaning data...")
    df = clean_criteo_data(df)
    print(f"Cleaned shape: {df.shape}")
    print(f"Click rate: {df['label'].mean():.6f}")

    numeric_cols, categorical_cols = get_feature_columns()

    print("\n[3] Splitting train / validation data...")
    train_df, valid_df = split_train_valid(
        df,
        valid_size=args.valid_size,
        random_state=args.seed,
    )

    print(f"Train samples: {len(train_df)}")
    print(f"Valid samples: {len(valid_df)}")

    print("\n[4] Preparing FM features...")
    train_features, valid_features, fm_categorical_cols = prepare_features(
        train_df=train_df,
        valid_df=valid_df,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        min_category_freq=args.min_category_freq,
        cross_pairs=cross_pairs,
        use_feature_engineering=use_feature_engineering,
    )

    print(f"Numerical fields    : {len(numeric_cols)}")
    print(f"Categorical fields  : {len(fm_categorical_cols)}")

    train_dataset = CTRFMDataset(
        df=train_features,
        numeric_cols=numeric_cols,
        categorical_cols=fm_categorical_cols,
        n_hash_features=args.n_hash_features,
    )

    valid_dataset = CTRFMDataset(
        df=valid_features,
        numeric_cols=numeric_cols,
        categorical_cols=fm_categorical_cols,
        n_hash_features=args.n_hash_features,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    num_features = len(numeric_cols) + args.n_hash_features

    print(f"Total FM feature space: {num_features}")

    print("\n[5] Building FM model...")
    model = FactorizationMachine(
        num_features=num_features,
        embed_dim=args.embed_dim,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    print("\n[6] Training...")
    best_auc = -1.0
    best_results = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        valid_results = evaluate_model(
            model=model,
            data_loader=valid_loader,
            device=device,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.6f} | "
            f"valid_auc={valid_results['auc']:.6f} | "
            f"valid_logloss={valid_results['logloss']:.6f}"
        )

        if valid_results["auc"] > best_auc:
            best_auc = valid_results["auc"]
            best_results = valid_results.copy()

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_features": num_features,
                    "embed_dim": args.embed_dim,
                    "n_hash_features": args.n_hash_features,
                    "numeric_cols": numeric_cols,
                    "categorical_cols": fm_categorical_cols,
                    "cross_pairs": cross_pairs,
                    "min_category_freq": args.min_category_freq,
                },
                save_model_path,
            )

    print("\n[7] Best validation results")
    print("-" * 80)
    print(f"AUC     : {best_results['auc']:.6f}")
    print(f"LogLoss : {best_results['logloss']:.6f}")
    print(f"Model saved to: {save_model_path}")

    print("\n[8] Saving experiment result...")
    experiment_result = {
        "experiment_name": experiment_name,
        "model_type": "fm",
        "n_hash_features": args.n_hash_features,
        "embed_dim": args.embed_dim,
        "enable_feature_engineering": use_feature_engineering,
        "min_category_freq": args.min_category_freq,
        "cross_pairs": args.cross_pairs,
        "nrows": args.nrows,
        "valid_ratio": args.valid_size,
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "num_numeric_features": len(numeric_cols),
        "num_categorical_features": len(fm_categorical_cols),
        "click_rate": df["label"].mean(),
        "auc": best_results["auc"],
        "logloss": best_results["logloss"],
        "data_path": args.data_path,
        "model_path": save_model_path,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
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