"""End-to-end NV-center detection pipeline: HDF5 scan -> LoG -> CNN features -> RF top-K overlay."""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from tensorflow.keras.models import load_model

from src.config import DEFAULT_MODELS_DIR, DEFAULT_OUTPUT_DIR
from src.model import build_feature_extractor
from src.object_detection import detect_candidates_in_scan


def run_pipeline(
    scan_dir: Path,
    cnn_path: Path,
    rf_path: Path,
    top_k: int = 5,
    square_size: int = 15,
    output_path: Path | None = None,
    show: bool = True,
):
    h5_files = list(scan_dir.glob("*Candidates.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No *Candidates.h5 found in {scan_dir}")
    h5_path = h5_files[0]

    t0 = time.perf_counter()
    norm, patches, coords = detect_candidates_in_scan(h5_path)
    if not patches:
        raise RuntimeError(f"No LoG blob candidates found in {h5_path}")

    X = np.stack(patches)[..., np.newaxis]

    cnn = load_model(cnn_path)
    rf = joblib.load(rf_path)
    feat_model = build_feature_extractor(cnn)
    feats = feat_model.predict(X, verbose=0)
    probs = rf.predict_proba(feats)[:, 1]

    k = min(top_k, len(probs))
    top_idx = np.argsort(probs)[-k:]
    top_blobs = [coords[i] for i in top_idx]
    top_probs = probs[top_idx]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Full scan processing time ({len(patches)} candidates): {elapsed_ms:.1f} ms")

    half_sq = square_size // 2
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(norm, cmap="hot")
    for (x, y, _), p in zip(top_blobs, top_probs):
        rect = Rectangle(
            (x - half_sq, y - half_sq),
            square_size,
            square_size,
            edgecolor="green",
            facecolor="none",
            lw=2,
        )
        ax.add_patch(rect)
        ax.text(x, y - half_sq - 2, f"{p:.2f}", color="yellow", ha="center", va="bottom", fontsize=8)
    ax.set_axis_off()
    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight")
        print(f"Saved annotated scan to {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run full NV-center detection pipeline on one scan folder.")
    parser.add_argument("--scan-dir", type=Path, required=True, help="Directory containing a *Candidates.h5 file.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    run_pipeline(
        scan_dir=args.scan_dir,
        cnn_path=args.models_dir / "cnn_nv_model.keras",
        rf_path=args.models_dir / "rf_nv_classifier.joblib",
        top_k=args.top_k,
        output_path=args.output_dir / "pipeline_top_candidates.pdf",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
