import os
from datetime import datetime

import pandas as pd


def save_experiment_result(result: dict, metrics_path: str = "reports/metrics.csv") -> pd.DataFrame:
    """
    Save one experiment result to a CSV file.

    If the CSV file already exists, append the new result.
    If the CSV file does not exist, create a new one.

    Parameters
    ----------
    result:
        A dictionary containing experiment information, such as
        model type, AUC, LogLoss, data size, and hyperparameters.

    metrics_path:
        Path to the CSV file used to store experiment records.

    Returns
    -------
    all_results:
        A pandas DataFrame containing all saved experiment results.
    """
    metrics_dir = os.path.dirname(metrics_path)
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)

    result = result.copy()
    result["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_result_df = pd.DataFrame([result])

    if os.path.exists(metrics_path):
        old_results_df = pd.read_csv(metrics_path)
        all_results = pd.concat(
            [old_results_df, new_result_df],
            ignore_index=True,
        )
    else:
        all_results = new_result_df

    all_results.to_csv(metrics_path, index=False)

    return all_results


def load_experiment_results(metrics_path: str = "reports/metrics.csv") -> pd.DataFrame:
    """
    Load saved experiment results.

    Parameters
    ----------
    metrics_path:
        Path to the CSV file.

    Returns
    -------
    results:
        A pandas DataFrame containing experiment records.
        If the file does not exist, return an empty DataFrame.
    """
    if not os.path.exists(metrics_path):
        return pd.DataFrame()

    return pd.read_csv(metrics_path)