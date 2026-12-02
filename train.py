"""Train Random Forest and HistGradientBoosting failure models from Backblaze CSVs.

Usage:
  python train.py --horizon 3 --algo hgb
  python train.py --horizon 3 --algo both --model-filter ST12000NM0008
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pdm.config import DATA_DIR, DEFAULT_HORIZON_DAYS, FEATURES, MODEL_DIR
from pdm.data_loader import list_daily_csvs, load_drive_rows, scan_failed_drives
from pdm.models import (
    MODEL_REGISTRY,
    evaluate_classifier,
    save_model_bundle,
    select_threshold_f1,
    train_classifier,
)
from pdm.preprocessing import (
    add_trend_features,
    clean_smart_dataframe,
    label_failure_horizon,
    split_by_drive,
)


def run_training(
    *,
    horizon: int,
    algo: str,
    healthy_frac: float,
    model_filter: str | None,
    data_dir: Path,
    out_dir: Path,
) -> dict[str, dict]:
    """Execute full leakage-free training, validation thresholding, and test evaluation."""
    files = list_daily_csvs(data_dir)
    print(f"Found {len(files)} daily CSV files in {data_dir}")

    failed_map, fail_by_model = scan_failed_drives(files)
    print(f"Failed drives found: {len(failed_map)}")

    selected_filter = model_filter
    if selected_filter == "auto":
        if not fail_by_model:
            raise SystemExit("Cannot auto-select drive model: no failures found in dataset.")
        selected_filter = fail_by_model.most_common(1)[0][0]
        print(f"Auto-selected drive model: {selected_filter} ({fail_by_model[selected_filter]} failures)")

    raw_df = load_drive_rows(
        files,
        failed_serials=set(failed_map),
        healthy_frac=healthy_frac,
        model_filter=selected_filter,
    )
    cleaned_df = clean_smart_dataframe(raw_df)
    featured_df = add_trend_features(cleaned_df)
    labelled_df = label_failure_horizon(featured_df, horizon_days=horizon)
    print(
        f"Prepared rows: {len(labelled_df)} | "
        f"positives (<= {horizon}d): {int(labelled_df['label'].sum())} "
        f"({labelled_df['label'].mean():.2%})"
    )

    splits = split_by_drive(labelled_df, FEATURES)
    algos = ["rf", "hgb"] if algo == "both" else [algo]

    results: dict[str, dict] = {}
    best_algo: str | None = None
    best_score = -1.0

    for name in algos:
        label = MODEL_REGISTRY[name][0]
        print(f"\n--- Training {label} ({name}) ---")
        clf = train_classifier(name, splits.X_train, splits.y_train)

        threshold = select_threshold_f1(clf, splits.X_val, splits.y_val)
        val_metrics = evaluate_classifier(clf, splits.X_val, splits.y_val, threshold)
        test_metrics = evaluate_classifier(clf, splits.X_test, splits.y_test, threshold)

        payload = {
            "algo": name,
            "horizon_days": horizon,
            "threshold": round(threshold, 4),
            "validation": {
                "accuracy": val_metrics["accuracy"],
                "balanced_accuracy": val_metrics["balanced_accuracy"],
                "roc_auc": val_metrics["roc_auc"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1": val_metrics["f1"],
                "false_positive_rate": val_metrics["false_positive_rate"],
                "false_negative_rate": val_metrics["false_negative_rate"],
                "confusion_matrix": val_metrics["confusion_matrix"],
            },
            **test_metrics,
        }

        print(
            f"[Validation] F1={val_metrics['f1']:.3f} | Recall={val_metrics['recall']:.3f} | "
            f"Precision={val_metrics['precision']:.3f} | Threshold={threshold:.4f}"
        )
        print(
            f"[Test Set]   Accuracy={test_metrics['accuracy']:.3f} | "
            f"Balanced Acc={test_metrics['balanced_accuracy']:.3f} | "
            f"ROC-AUC={test_metrics['roc_auc'] or 0.0:.3f} | "
            f"FPR={test_metrics['false_positive_rate']:.4f} | "
            f"FNR={test_metrics['false_negative_rate']:.4f}"
        )
        print("Test Confusion Matrix [[TN, FP], [FN, TP]]:", test_metrics["confusion_matrix"])

        save_model_bundle(
            model=clf,
            features=FEATURES,
            threshold=threshold,
            horizon_days=horizon,
            model_path=out_dir / f"model_{name}.joblib",
            metrics=payload,
            metrics_path=out_dir / f"metrics_{name}.json",
        )
        results[name] = {"model": clf, "threshold": threshold, "metrics": payload}

        if test_metrics["balanced_accuracy"] > best_score:
            best_score = test_metrics["balanced_accuracy"]
            best_algo = name

    if best_algo is not None:
        winner = results[best_algo]
        save_model_bundle(
            model=winner["model"],
            features=FEATURES,
            threshold=winner["threshold"],
            horizon_days=horizon,
            model_path=out_dir / "model.joblib",
            metrics=winner["metrics"],
            metrics_path=out_dir / "metrics.json",
        )
        print(f"\nSaved active model ({best_algo}) -> {out_dir / 'model.joblib'}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SMART drive failure prediction models.")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON_DAYS, help="Prediction window in days")
    parser.add_argument("--algo", choices=["rf", "hgb", "both"], default="rf")
    parser.add_argument("--healthy-frac", type=float, default=0.1, help="Fraction of healthy drives to sample")
    parser.add_argument("--model-filter", default=None, help="Filter drive model or 'auto'")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()

    run_training(
        horizon=args.horizon,
        algo=args.algo,
        healthy_frac=args.healthy_frac,
        model_filter=args.model_filter,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
