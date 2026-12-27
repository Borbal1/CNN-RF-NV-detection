"""Extract, background-subtract, balance, and optionally visualize GOOD/BAD NV-center patches."""

import argparse
import re
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    ANGLE_PATH,
    BG_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_SAMPLES,
    HALF_PATCH,
    IMG_PATH,
    PIXEL_SIZE_NM_FALLBACK,
)

STATUS_PATTERN = re.compile(r"x=([-\d\.]+),\s*y=([-\d\.]+).*-\s*(GOOD|BAD)", re.I)


def extract_balanced_patches(data_root: Path, samples=DEFAULT_SAMPLES, seed: int = 42):
    """Parse confocal .h5 scans and status logs into a class-balanced patch dataset."""
    all_patches, all_labels = [], []
    scan_vis = []

    for sample in samples:
        base = data_root / sample
        sf, rs = base / "scan_fields", base / "results"
        if not sf.is_dir() or not rs.is_dir():
            continue

        for sd in sorted(sf.iterdir()):
            if not sd.is_dir():
                continue
            h5s = list(sd.glob("*Candidates.h5"))
            txts = list(rs.glob(f"*_{sd.name}_xyz_positions_status.txt"))
            if len(h5s) != 1 or len(txts) != 1:
                continue
            h5p, txtp = h5s[0], txts[0]

            with h5py.File(h5p, "r") as f:
                img = f[IMG_PATH][()].astype("float32")
                pix_nm = float(f[IMG_PATH].attrs.get("pixel_size_nm", PIXEL_SIZE_NM_FALLBACK))
                angle = float(f[ANGLE_PATH][()]) if ANGLE_PATH in f else 0.0
                bg = float(f[BG_PATH][()]) if BG_PATH in f else 0.0
            img = np.clip(img - bg, 0, None)

            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            ny, nx = img.shape
            pix_um, cy, cx = pix_nm / 1000.0, ny / 2.0, nx / 2.0

            patches, labels = [], []
            with txtp.open(encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    m = STATUS_PATTERN.search(line)
                    if not m:
                        continue
                    x_um, y_um = map(float, m.groups()[:2])
                    good = m.group(3).upper() == "GOOD"

                    x_r = x_um * c + y_um * s
                    y_r = -x_um * s + y_um * c

                    col = int(round(cx + x_r / pix_um))
                    row = int(round(cy - y_r / pix_um))

                    y0, y1 = row - HALF_PATCH, row + HALF_PATCH + 1
                    x0, x1 = col - HALF_PATCH, col + HALF_PATCH + 1
                    if y0 < 0 or x0 < 0 or y1 > ny or x1 > nx:
                        continue

                    patch = img[y0:y1, x0:x1]
                    patches.append(patch)
                    labels.append(good)
                    all_patches.append(patch)
                    all_labels.append(good)

            if patches:
                scan_vis.append((sd.name, str(h5p), patches, labels))

    if not all_patches:
        raise RuntimeError(f"No valid scan patches found under {data_root}")

    all_patches_np = np.stack(all_patches)
    all_labels_np = np.array(all_labels, dtype=np.int64)
    good_idx = np.where(all_labels_np == 1)[0]
    bad_idx = np.where(all_labels_np == 0)[0]

    rng = np.random.default_rng(seed)
    n_keep = min(len(good_idx), len(bad_idx))
    keep_bad = rng.choice(bad_idx, size=n_keep, replace=False)
    sel_idx = np.concatenate([good_idx[:n_keep], keep_bad])
    rng.shuffle(sel_idx)

    return all_patches_np[sel_idx], all_labels_np[sel_idx], scan_vis


def plot_scan_examples(scan_vis, save_path: Path | None = None):
    """Display one GOOD and one BAD example patch per scan field."""
    n = len(scan_vis)
    if n == 0:
        return
    fig, axes = plt.subplots(3, n, figsize=(2 * n, 6), constrained_layout=True)
    if n == 1:
        axes = axes[:, np.newaxis]

    for i, (scan, h5path, patches, labels) in enumerate(scan_vis):
        n_good = sum(labels)
        n_bad = len(labels) - n_good
        sample_id = Path(h5path).parents[2].name

        ax0 = axes[0, i]
        ax0.axis("off")
        ax0.text(0.5, 0.65, sample_id, ha="center", va="center", fontsize=9, fontweight="bold")
        ax0.text(0.5, 0.35, scan, ha="center", va="center", fontsize=8)
        ax0.text(0.5, 0.08, f"GOOD {n_good}   BAD {n_bad}", ha="center", va="center", fontsize=8)

        ax1 = axes[1, i]
        ax1.axis("off")
        if True in labels:
            ax1.imshow(patches[labels.index(True)], cmap="hot", origin="upper")
        else:
            ax1.text(0.5, 0.5, "No GOOD", ha="center", va="center", fontsize=7)
        ax1.set_ylabel("GOOD", rotation=0, labelpad=18, fontsize=8)

        ax2 = axes[2, i]
        ax2.axis("off")
        if False in labels:
            ax2.imshow(patches[labels.index(False)], cmap="hot", origin="upper")
        else:
            ax2.text(0.5, 0.5, "No BAD", ha="center", va="center", fontsize=7)
        ax2.set_ylabel("BAD", rotation=0, labelpad=22, fontsize=8)

    plt.suptitle("Per-scan counts and first GOOD/BAD examples", y=1.03)
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Prepare balanced NV-center patches from RTCS HDF5 scans.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root folder containing sample folders (04A2, ...).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory to save X_balanced.npy and y_balanced.npy.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true", help="Visualize GOOD/BAD examples per scan.")
    args = parser.parse_args()

    X_bal, y_bal, scan_vis = extract_balanced_patches(args.data_root, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "X_balanced.npy", X_bal)
    np.save(args.output_dir / "y_balanced.npy", y_bal)
    print(f"Saved balanced, background-subtracted data to {args.output_dir}: X={X_bal.shape}, y={y_bal.shape}")

    if args.plot:
        plot_scan_examples(scan_vis)


if __name__ == "__main__":
    main()
