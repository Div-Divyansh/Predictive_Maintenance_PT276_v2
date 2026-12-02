"""Extensible ML model registry, training, validation thresholding, evaluation, and persistence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def _build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=0,
    )


def _build_hist_gradient_boosting() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.1,
        max_depth=6,
        class_weight="balanced",
        random_state=0,
    )


# Registry makes adding future estimators (e.g. LogisticRegression, DecisionTree) a single entry.
MODEL_REGISTRY: dict[str, tuple[str, Callable[[], ClassifierMixin]]] = {
    "rf": ("Random Forest", _build_random_forest),
    "hgb": ("Gradient Boosting", _build_hist_gradient_boosting),
}


def train_classifier(algo: str, X_train: pd.DataFrame, y_train: pd.Series) -> ClassifierMixin:
    """Instantiate and fit a registered binary failure classifier."""
    if algo not in MODEL_REGISTRY:
        raise ValueError(f"Unknown algorithm '{algo}'. Supported: {sorted(MODEL_REGISTRY)}")
    _, factory = MODEL_REGISTRY[algo]
    clf = factory()
    clf.fit(X_train, y_train)
    return clf


def select_threshold_f1(clf: ClassifierMixin, X_val: pd.DataFrame, y_val: pd.Series) -> float:
    """Choose the probability threshold maximizing F1 on the validation split."""
    if y_val.nunique() < 2:
        return 0.5
    proba = clf.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, proba)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2.0 * precision * recall / np.clip(precision + recall, 1e-9, None)
    best_idx = int(np.argmax(f1[:-1]))
    return float(thresholds[best_idx])


def evaluate_classifier(
    clf: ClassifierMixin,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """Compute classification metrics, confusion matrix, ROC-AUC, FPR, and FNR."""
    proba = clf.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    roc_auc = float(roc_auc_score(y, proba)) if y.nunique() == 2 else None
    report = classification_report(y, pred, labels=[0, 1], output_dict=True, zero_division=0)

    return {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": roc_auc,
        "precision": float(report["1"]["precision"]),
        "recall": float(report["1"]["recall"]),
        "f1": float(report["1"]["f1-score"]),
        "false_positive_rate": round(fpr, 6),
        "false_negative_rate": round(fnr, 6),
        "report": report,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def save_model_bundle(
    model: ClassifierMixin,
    features: Sequence[str],
    threshold: float,
    horizon_days: int,
    model_path: Path,
    metrics: dict[str, Any],
    metrics_path: Path,
) -> None:
    """Persist trained model bundle and evaluation metrics atomically."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "features": list(features),
        "threshold": float(threshold),
        "horizon_days": int(horizon_days),
    }
    joblib.dump(bundle, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """Load and validate a persisted joblib model bundle."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run 'python train.py' first."
        )
    try:
        bundle = joblib.load(model_path)
    except Exception as exc:
        raise ValueError(f"Failed to load model file {model_path}: {exc}") from exc

    required = {"model", "features", "threshold", "horizon_days"}
    if not isinstance(bundle, dict) or not required.issubset(bundle.keys()):
        raise ValueError(
            f"Incompatible model bundle at {model_path}; missing keys {sorted(required)}"
        )
    if not hasattr(bundle["model"], "predict_proba"):
        raise ValueError(f"Loaded estimator in {model_path} does not support predict_proba().")
    return bundle
