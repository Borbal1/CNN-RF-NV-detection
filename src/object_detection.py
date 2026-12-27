"""Standalone Laplacian-of-Gaussian (LoG) candidate detector for confocal microscopy scans."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage import exposure
from skimage.feature import blob_log

from src.config import BG_PATH, DEFAULT_DATA_DIR, DEFAULT_SAMPLES, HALF_PATCH, IMG_PATH


def detect_candidates_in_scan(h5_path: Path):
    """Run high-pass filtering and LoG blob detection on a single HDF5 scan."""
    with h5py.File(h5_path, "r") as f:
        img = f[IMG_PATH][()].astype("float32")
        bg = float(f[BG_PATH][()]) if BG_PATH in f else 0.0

    img = np.clip(img - bg, 0, None)
    norm_img = exposure.rescale_intensity(img, out_range=(0, 1))
    blurred = gaussian_filter(norm_img, sigma=5)
    highpass = exposure.rescale_intensity(norm_img - blurred, out_range=(0, 1))

    blobs = blob_log(highpass, min_sigma=1.5, max_sigma=2.2, num_sigma=10, threshold=0.03)
    blobs = [b for b in blobs if 1.5 < b[2] < 2.05]

    patches, coords = [], []
    for y, x, sigma in blobs:
        yi, xi = int(round(y)), int(round(x))
        y0, y1 = yi - HALF_PATCH, yi + HALF_PATCH + 1
        x0, x1 = xi - HALF_PATCH, xi + HALF_PATCH + 1
        if y0 < 0 or x0 < 0 or y1 > img.shape[0] or x1 > img.shape[1]:
            continue
        patches.append(img[y0:y1, x0:x1])
        coords.append((xi, yi, float(sigma)))

    return norm_img, patches, coords


def main():
    parser = argparse.ArgumentParser(description="Detect NV-center candidates across RTCS scans with LoG.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root folder containing sample folders.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--plot", action="store_true", help="Plot candidate counts histogram.")
    args = parser.parse_args()

    all_candidates = []
    candidate_scan_labels = []
    scan_nv_counts = {}

    for sample in DEFAULT_SAMPLES:
        sf = args.data_root / sample / "scan_fields"
        if not sf.is_dir():
            continue
        for sd in sorted(sf.iterdir()):
            if not sd.is_dir():
                continue
            h5s = list(sd.glob("*Candidates.h5"))
            if len(h5s) != 1:
                continue
            _, patches, _ = detect_candidates_in_scan(h5s[0])
            scan_nv_counts[sd.name] = len(patches)
            all_candidates.extend(patches)
            candidate_scan_labels.extend([sd.name] * len(patches))
            print(f"Scan {sample}/{sd.name}: {len(patches)} candidates")

    if all_candidates:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        all_np = np.stack(all_candidates)
        labels_np = np.array(candidate_scan_labels)
        np.save(args.output_dir / "nv_center_candidates.npy", all_np)
        np.save(args.output_dir / "nv_center_scan_labels.npy", labels_np)
        print(f"Saved {len(all_np)} candidate patches to {args.output_dir}")
    else:
        print("No candidates detected.")

    if args.plot and scan_nv_counts:
        plt.figure(figsize=(12, 4))
        plt.bar(list(scan_nv_counts.keys()), list(scan_nv_counts.values()), color="royalblue")
        plt.xticks(rotation=45, ha="right")
        plt.xlabel("Scan Field Name")
        plt.ylabel("Detected NV-Center Candidates")
        plt.title("Number of NV-Center Candidates per Scan")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
