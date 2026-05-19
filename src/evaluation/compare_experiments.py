import argparse
import os

import pandas as pd

from src.utils.experiment_logger import load_experiment_results


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """
    Convert a pandas DataFrame to a simple Markdown table.

    This avoids requiring extra dependencies such as tabulate.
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
                value = f"{value:.6f}"

            values.append(str(value))

        rows.append("| " + " | ".join(values) + " |")

    return "\n".join([header, separator] + rows)


def build_comparison_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a clean comparison table from all experiment results.

    The table is sorted by:
        1. AUC descending
        2. LogLoss ascending
    """
    if results_df.empty:
        return results_df

    display_columns = [
    "experiment_name",
    "model_type",
    "n_hash_features",
    "embed_dim",
    "hidden_dims",
    "dropout",
    "enable_feature_engineering",
    "min_category_freq",
    "cross_pairs",
    "nrows",
    "train_samples",
    "valid_samples",
    "click_rate",
    "auc",
    "logloss",
    "epochs",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "model_path",
    "timestamp",
    ]

    available_columns = [
        col for col in display_columns if col in results_df.columns
    ]

    comparison_df = results_df[available_columns].copy()

    if "auc" in comparison_df.columns and "logloss" in comparison_df.columns:
        comparison_df = comparison_df.sort_values(
            by=["auc", "logloss"],
            ascending=[False, True],
        )

    comparison_df = comparison_df.reset_index(drop=True)

    return comparison_df


def save_markdown_report(
    comparison_df: pd.DataFrame,
    report_path: str = "reports/model_comparison.md",
):
    """
    Save the model comparison table as a Markdown report.
    """
    report_dir = os.path.dirname(report_path)
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)

    markdown_table = dataframe_to_markdown(comparison_df)

    content = "# Model Comparison Report\n\n"

    if comparison_df.empty:
        content += "No experiment results found.\n"
    else:
        content += "The table is sorted by AUC in descending order and LogLoss in ascending order.\n\n"
        content += markdown_table
        content += "\n"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)


def parse_args():
    parser = argparse.ArgumentParser(description="Compare CTR experiments")

    parser.add_argument(
        "--metrics_path",
        type=str,
        default="reports/metrics.csv",
        help="Path to the saved experiment metrics CSV file.",
    )

    parser.add_argument(
        "--report_path",
        type=str,
        default="reports/model_comparison.md",
        help="Path to save the Markdown comparison report.",
    )

    parser.add_argument(
    "--data_keyword",
    type=str,
    default=None,
    help="Only keep experiments whose data_path contains this keyword.",
    )

    parser.add_argument(
    "--min_nrows",
    type=int,
    default=None,
    help="Only keep experiments with nrows >= this value.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    results_df = load_experiment_results(args.metrics_path)

    if args.data_keyword is not None and "data_path" in results_df.columns:
        results_df = results_df[
            results_df["data_path"].astype(str).str.contains(
                args.data_keyword,
                case=False,
                na=False,
                )
        ]

    if args.min_nrows is not None and "nrows" in results_df.columns:
        results_df["nrows"] = pd.to_numeric(
            results_df["nrows"],
            errors="coerce",
        )

        results_df = results_df[results_df["nrows"] >= args.min_nrows]

    if results_df.empty:
        print(f"No experiment results found at: {args.metrics_path}")
        return

    comparison_df = build_comparison_table(results_df)

    print("\nModel Comparison Table")
    print("=" * 100)
    print(comparison_df.to_string(index=False))

    save_markdown_report(
        comparison_df,
        report_path=args.report_path,
    )

    print("\nComparison report saved to:")
    print(args.report_path)


if __name__ == "__main__":
    main()