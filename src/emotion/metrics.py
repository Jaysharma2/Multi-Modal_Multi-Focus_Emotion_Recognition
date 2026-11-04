"""Metrics: WA (accuracy), UA (balanced accuracy = mean per-class recall), macro-F1, confusion matrix."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from .labels import CLASSES

HEADLINE_METRICS: tuple[str, ...] = ("wa", "ua", "macro_f1")


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], classes: Sequence[str] = CLASSES) -> dict:
    """WA/UA follow the notebooks (``accuracy_score`` / ``balanced_accuracy_score``); macro-F1 and the confusion
    matrix (rows = true class, columns = predicted class) are new."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    recall = {cls: (float(cm[i, i] / support[i]) if support[i] else None) for i, cls in enumerate(classes)}
    return {
        "n": int(y_true.size),
        "wa": float(accuracy_score(y_true, y_pred)),
        "ua": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_recall": recall,
        "support": {cls: int(support[i]) for i, cls in enumerate(classes)},
        "confusion_matrix": cm.tolist(),
    }


def mean_std(values: Sequence[float]) -> dict:
    """Mean and sample standard deviation (ddof=1; 0.0 for a single value)."""
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
        "values": [float(v) for v in arr],
    }


def summarize(results: Sequence[dict], keys: Sequence[str] = HEADLINE_METRICS) -> dict:
    """Aggregate per-fold metric dicts: mean +- std of each headline metric and the summed confusion matrix."""
    if not results:
        raise ValueError("no results to summarise")
    summary = {key: mean_std([r[key] for r in results]) for key in keys}
    summary["confusion_matrix_sum"] = np.sum([np.asarray(r["confusion_matrix"]) for r in results], axis=0).tolist()
    summary["n_folds"] = len(results)
    return summary


def format_mean_std(stats: dict, scale: float = 100.0, digits: int = 2) -> str:
    return f"{scale * stats['mean']:.{digits}f} ± {scale * stats['std']:.{digits}f}"
