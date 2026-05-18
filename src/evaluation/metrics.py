from sklearn.metrics import roc_auc_score, log_loss


def evaluate_binary_classification(y_true, y_prob) -> dict:
    """
    Evaluate binary CTR prediction.

    AUC:
        Measures ranking quality.
        Higher is better.

    LogLoss:
        Measures probability calibration.
        Lower is better.
    """
    results = {
        "auc": roc_auc_score(y_true, y_prob),
        "logloss": log_loss(y_true, y_prob),
    }

    return results