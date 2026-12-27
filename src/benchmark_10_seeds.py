"""Multi-seed benchmark comparing Logistic Regression, CNN, and CNN + Random Forest."""

import argparse
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import set_random_seed

from src.config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR
from src.model import (
    augment_training_set,
    build_cnn,
    build_feature_extractor,
    compute_classification_metrics,
    default_callbacks,
)


def print_summary(name: str, arr: np.ndarray):
    """Print mean +/- SD for ROC-AUC, accuracy, recall, and precision."""
    ddof = 1 if len(arr) > 1 else 0
    print(
        f"{name:10s}  "
        f"ROC-AUC {arr[:, 0].mean():.3f} ± {arr[:, 0].std(ddof=ddof):.3f}   "
        f"ACC {arr[:, 1].mean():.3f} ± {arr[:, 1].std(ddof=ddof):.3f}   "
        f"REC {arr[:, 2].mean():.3f} ± {arr[:, 2].std(ddof=ddof):.3f}   "
        f"PREC {arr[:, 3].mean():.3f} ± {arr[:, 3].std(ddof=ddof):.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Benchmark LogReg, CNN, and CNN+RF across random seeds.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--aug-target", type=int, default=10_000)
    parser.add_argument("--rf-trees", type=int, default=500)
    parser.add_argument("--rf-depth", type=int, default=12)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    X = np.load(args.data_dir / "X_balanced.npy").astype("float32")
    y = np.load(args.data_dir / "y_balanced.npy")
    if X.ndim == 3:
        X = X[..., np.newaxis]

    rec_lr, rec_cnn, rec_rf, run_times = [], [], [], []
    first_curves = {}

    for seed in range(args.seeds):
        t0 = time.time()
        print(f"\n=== Seed {seed} ===")
        random.seed(seed)
        np.random.seed(seed)
        set_random_seed(seed)

        X_tr, X_tmp, y_tr, y_tmp = train_test_split(
            X, y, test_size=0.20, random_state=seed, stratify=y
        )
        X_va, X_te, y_va, y_te = train_test_split(
            X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp
        )

        X_tr, y_tr = augment_training_set(
            X_tr,
            y_tr,
            target_size=args.aug_target,
            brightness_range=(0.95, 1.05),
            seed=seed,
        )

        # 1. Logistic Regression baseline
        lr = LogisticRegression(max_iter=500)
        lr.fit(X_tr.reshape(len(X_tr), -1), y_tr)
        mb_lr = compute_classification_metrics(
            y_te, lr.predict_proba(X_te.reshape(len(X_te), -1))[:, 1]
        )
        rec_lr.append([mb_lr["rocauc"], mb_lr["acc"], mb_lr["rec_s"], mb_lr["prec_s"]])

        # 2. CNN
        cnn = build_cnn(input_shape=X.shape[1:], learning_rate=1e-4)
        cnn.fit(
            X_tr,
            y_tr,
            validation_data=(X_va, y_va),
            epochs=15,
            batch_size=32,
            callbacks=default_callbacks(min_lr=1e-7, verbose=0),
            verbose=0,
        )
        mb_cnn = compute_classification_metrics(y_te, cnn.predict(X_te, verbose=0).ravel())
        rec_cnn.append([mb_cnn["rocauc"], mb_cnn["acc"], mb_cnn["rec_s"], mb_cnn["prec_s"]])

        # 3. Random Forest on frozen CNN dense features
        feat_ex = build_feature_extractor(cnn)
        rf = RandomForestClassifier(
            n_estimators=args.rf_trees,
            max_depth=args.rf_depth,
            random_state=seed,
        )
        rf.fit(feat_ex.predict(X_tr, verbose=0), y_tr)
        mb_rf = compute_classification_metrics(
            y_te, rf.predict_proba(feat_ex.predict(X_te, verbose=0))[:, 1]
        )
        rec_rf.append([mb_rf["rocauc"], mb_rf["acc"], mb_rf["rec_s"], mb_rf["prec_s"]])

        run_times.append(time.time() - t0)
        if seed == 0:
            first_curves = {"lr": mb_lr, "cnn": mb_cnn, "rf": mb_rf}

    print(f"\n===== Mean ± SD over {args.seeds} seeds =====")
    print_summary("LogReg", np.array(rec_lr))
    print_summary("CNN", np.array(rec_cnn))
    print_summary("CNN+RF", np.array(rec_rf))
    ddof = 1 if len(run_times) > 1 else 0
    print(f"\nAverage wall-time per seed: {np.mean(run_times):.1f} s ± {np.std(run_times, ddof=ddof):.1f} s")

    fig = plt.figure(figsize=(5, 5))
    plt.plot(first_curves["lr"]["fpr"], first_curves["lr"]["tpr"], label=f"LogReg AUC={first_curves['lr']['rocauc']:.3f}")
    plt.plot(first_curves["cnn"]["fpr"], first_curves["cnn"]["tpr"], label=f"CNN    AUC={first_curves['cnn']['rocauc']:.3f}")
    plt.plot(first_curves["rf"]["fpr"], first_curves["rf"]["tpr"], label=f"CNN+RF AUC={first_curves['rf']['rocauc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.title("ROC Curves (Seed 0)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(ls=":")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "roc_curves_10seeds.pdf"
    plt.savefig(out_file, bbox_inches="tight")
    print(f"Saved ROC curve figure to {out_file}")
    plt.tight_layout()
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
