"""Train the CNN backbone and Random Forest head on balanced NV-center patches."""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.config import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_OUTPUT_DIR
from src.model import (
    augment_training_set,
    build_cnn,
    build_feature_extractor,
    compute_classification_metrics,
    default_callbacks,
)


def print_metrics_block(name: str, metrics: dict):
    print(f"\n=== {name} ===")
    print("Confusion matrix [[TN FP]\n                  [FN TP]]:")
    print(metrics["cm"])
    print(f"Accuracy : {metrics['acc']:.3f}")
    print(f"Precision: {metrics['prec_s']:.3f}")
    print(f"Recall   : {metrics['rec_s']:.3f}")
    print(f"F1-score : {metrics['f1']:.3f}")
    print(f"ROC-AUC  : {metrics['rocauc']:.3f}")
    print(f"PR-AUC   : {metrics['prauc']:.3f}")


def plot_roc_pr(m_cnn: dict, m_rf: dict, output_path: Path | None = None, show: bool = True):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(m_cnn["fpr"], m_cnn["tpr"], label=f"CNN  AUC = {m_cnn['rocauc']:.3f}")
    ax1.plot(m_rf["fpr"], m_rf["tpr"], label=f"RF   AUC = {m_rf['rocauc']:.3f}")
    ax1.plot([0, 1], [0, 1], "--", color="gray")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_title("ROC Curve")
    ax1.legend()

    ax2.plot(m_cnn["rec"], m_cnn["prec"], label=f"CNN  AP = {m_cnn['prauc']:.3f}")
    ax2.plot(m_rf["rec"], m_rf["prec"], label=f"RF   AP = {m_rf['prauc']:.3f}")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend()

    plt.tight_layout()
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved ROC/PR plot to {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate CNN + Random Forest classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--rf-trees", type=int, default=500)
    parser.add_argument("--rf-depth", type=int, default=10)
    parser.add_argument("--seed", type=int, default=57)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    X = np.load(args.data_dir / "X_balanced.npy").astype("float32")
    y = np.load(args.data_dir / "y_balanced.npy")
    if X.ndim == 3:
        X = X[..., np.newaxis]

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.20, random_state=args.seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=args.seed, stratify=y_tmp
    )
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    X_train, y_train = augment_training_set(X_train, y_train, seed=args.seed)

    model = build_cnn(input_shape=X.shape[1:], learning_rate=5e-4)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=32,
        callbacks=default_callbacks(min_lr=5e-7, verbose=1),
        verbose=2,
    )

    _, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"CNN test accuracy: {acc:.3f}")

    # Single-patch inference latency
    _ = model.predict(X_test[:1], verbose=0)
    t0 = time.perf_counter()
    _ = model.predict(X_test[:1], verbose=0)
    print(f"Inference time for a single patch: {(time.perf_counter() - t0) * 1_000:.2f} ms")

    # Random Forest head on frozen dense features
    feature_extractor = build_feature_extractor(model)
    X_train_feat = feature_extractor.predict(X_train, verbose=0)
    X_test_feat = feature_extractor.predict(X_test, verbose=0)

    rf = RandomForestClassifier(
        n_estimators=args.rf_trees,
        max_depth=args.rf_depth,
        random_state=42,
    )
    rf.fit(X_train_feat, y_train)

    # Save trained models
    args.models_dir.mkdir(parents=True, exist_ok=True)
    cnn_path = args.models_dir / "cnn_nv_model.keras"
    rf_path = args.models_dir / "rf_nv_classifier.joblib"
    model.save(cnn_path)
    joblib.dump(rf, rf_path)
    print(f"Saved models to {cnn_path} and {rf_path}")

    cnn_prob = model.predict(X_test, verbose=0).ravel()
    rf_prob = rf.predict_proba(X_test_feat)[:, 1]
    m_cnn = compute_classification_metrics(y_test, cnn_prob)
    m_rf = compute_classification_metrics(y_test, rf_prob)

    print_metrics_block("CNN", m_cnn)
    print_metrics_block(f"CNN + RF ({args.rf_trees} trees, depth {args.rf_depth})", m_rf)

    plot_roc_pr(m_cnn, m_rf, args.output_dir / "roc_pr_curves.png", show=not args.no_show)


if __name__ == "__main__":
    main()
