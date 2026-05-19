import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.ctr_torch_dataset import CTRFMDataset
from src.data.preprocess_criteo import (
    clean_criteo_data,
    get_feature_columns,
    read_criteo_data,
    split_train_valid,
)
from src.models.deepfm_model import DeepFM
from src.training.train_fm import (
    evaluate_model,
    parse_cross_pairs,
    prepare_features,
    set_seed,
    should_use_feature_engineering,
    train_one_epoch,
)
from src.utils.experiment_logger import save_experiment_result


def parse_hidden_dims(hidden_dims_text: str) -> list[int]:
    """
    Parse hidden dimensions from command line.

    Example
    -------
    Input:
        "128,64"

    Output:
        [128, 64]
    """
    if hidden_dims_text is None or hidden_dims_text.strip() == "":
        return [128, 64]

    return [
        int(dim.strip())
        for dim in hidden_dims_text.split(",")
        if dim.strip()
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train DeepFM for CTR prediction."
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
        help="Number of hashing buckets.",
    )

    parser.add_argument(
        "--embed_dim",
        type=int,
        default=8,
        help="Embedding dimension.",
    )

    parser.add_argument(
        "--hidden_dims",
        type=str,
        default="128,64",
        help="Hidden dimensions for deep part, such as 128,64.",
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=2048,
        help="Batch size.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of epochs.",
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
        help="Weight decay.",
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
        help="Optional cross feature pairs.",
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
        help="Path to save model.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed.",
    )

    return parser.parse_args()


def get_default_experiment_name(
    args,
    hidden_dims: list[int],
    use_feature_engineering: bool,
) -> str:
    """
    Build default experiment name.
    """
    if args.experiment_name is not None:
        return args.experiment_name

    hidden_text = "_".join(str(dim) for dim in hidden_dims)
    suffix = "_fe" if use_feature_engineering else ""

    return (
        f"deepfm_hash{args.n_hash_features}"
        f"_emb{args.embed_dim}"
        f"_hidden{hidden_text}"
        f"_rare{args.min_category_freq}"
        f"{suffix}"
    )


def get_default_model_path(args, experiment_name: str) -> str:
    """
    Build default model save path.
    """
    if args.save_model_path is not None:
        return args.save_model_path

    os.makedirs("reports", exist_ok=True)

    return f"reports/{experiment_name}.pt"


def main():
    args = parse_args()
    set_seed(args.seed)

    hidden_dims = parse_hidden_dims(args.hidden_dims)
    cross_pairs = parse_cross_pairs(args.cross_pairs)

    use_feature_engineering = should_use_feature_engineering(
        args,
        cross_pairs,
    )

    experiment_name = get_default_experiment_name(
        args,
        hidden_dims,
        use_feature_engineering,
    )

    save_model_path = get_default_model_path(args, experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("DeepFM Training")
    print("=" * 80)

    print(f"Experiment name      : {experiment_name}")
    print(f"Device               : {device}")
    print(f"Data path            : {args.data_path}")
    print(f"Rows                 : {args.nrows}")
    print(f"Hash features        : {args.n_hash_features}")
    print(f"Embedding dim        : {args.embed_dim}")
    print(f"Hidden dims          : {hidden_dims}")
    print(f"Dropout              : {args.dropout}")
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

    print("\n[4] Preparing DeepFM features...")
    train_features, valid_features, deepfm_categorical_cols = prepare_features(
        train_df=train_df,
        valid_df=valid_df,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        min_category_freq=args.min_category_freq,
        cross_pairs=cross_pairs,
        use_feature_engineering=use_feature_engineering,
    )

    num_fields = len(numeric_cols) + len(deepfm_categorical_cols)
    num_features = len(numeric_cols) + args.n_hash_features

    print(f"Numerical fields      : {len(numeric_cols)}")
    print(f"Categorical fields    : {len(deepfm_categorical_cols)}")
    print(f"Total fields          : {num_fields}")
    print(f"Total feature space   : {num_features}")

    train_dataset = CTRFMDataset(
        df=train_features,
        numeric_cols=numeric_cols,
        categorical_cols=deepfm_categorical_cols,
        n_hash_features=args.n_hash_features,
    )

    valid_dataset = CTRFMDataset(
        df=valid_features,
        numeric_cols=numeric_cols,
        categorical_cols=deepfm_categorical_cols,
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

    print("\n[5] Building DeepFM model...")
    model = DeepFM(
        num_features=num_features,
        num_fields=num_fields,
        embed_dim=args.embed_dim,
        hidden_dims=hidden_dims,
        dropout=args.dropout,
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
                    "num_fields": num_fields,
                    "embed_dim": args.embed_dim,
                    "hidden_dims": hidden_dims,
                    "dropout": args.dropout,
                    "n_hash_features": args.n_hash_features,
                    "numeric_cols": numeric_cols,
                    "categorical_cols": deepfm_categorical_cols,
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
        "model_type": "deepfm",
        "n_hash_features": args.n_hash_features,
        "embed_dim": args.embed_dim,
        "hidden_dims": args.hidden_dims,
        "dropout": args.dropout,
        "enable_feature_engineering": use_feature_engineering,
        "min_category_freq": args.min_category_freq,
        "cross_pairs": args.cross_pairs,
        "nrows": args.nrows,
        "valid_ratio": args.valid_size,
        "train_samples": len(train_df),
        "valid_samples": len(valid_df),
        "num_numeric_features": len(numeric_cols),
        "num_categorical_features": len(deepfm_categorical_cols),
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