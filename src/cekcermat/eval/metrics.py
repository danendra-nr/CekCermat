"""Evaluation metrics helpers for binary hoax classification."""
from typing import Any, Dict, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_prob: Optional[Any] = None,
    pos_label: int = 1,
) -> Dict[str, Any]:
    """Compute standard binary classification metrics and confusion matrix."""
    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=pos_label)),
        "recall": float(recall_score(y_true, y_pred, pos_label=pos_label)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=pos_label)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics


def summarize_cv_scores(cv_results: Dict[str, np.ndarray], folds: int) -> Dict[str, Any]:
    """Summarize cross_validate output into mean/std metrics."""
    return {
        "folds": folds,
        "mean_accuracy": float(np.mean(cv_results["test_accuracy"])),
        "std_accuracy": float(np.std(cv_results["test_accuracy"])),
        "mean_precision": float(np.mean(cv_results["test_precision"])),
        "std_precision": float(np.std(cv_results["test_precision"])),
        "mean_recall": float(np.mean(cv_results["test_recall"])),
        "std_recall": float(np.std(cv_results["test_recall"])),
        "mean_f1": float(np.mean(cv_results["test_f1"])),
        "std_f1": float(np.std(cv_results["test_f1"])),
        "mean_roc_auc": float(np.mean(cv_results["test_roc_auc"])),
        "std_roc_auc": float(np.std(cv_results["test_roc_auc"])),
        "individual_f1_scores": [float(x) for x in cv_results["test_f1"]],
    }
