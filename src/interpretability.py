"""Model interpretability: Grad-CAM overlays, top filter activations, and t-SNE embeddings."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.colors import ListedColormap
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from tensorflow.keras.models import load_model

from src.config import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_OUTPUT_DIR
from src.model import build_feature_extractor


def make_gradcam_heatmap(img_batch: np.ndarray, model, conv_layer_name: str):
    """Compute a normalized Grad-CAM heatmap for a single image batch."""
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(conv_layer_name).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)[0]
    conv_outputs = conv_outputs[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))

    cam = np.zeros(conv_outputs.shape[:2], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * conv_outputs[:, :, i]

    cam = np.maximum(cam, 0)
    cam /= cam.max() if cam.max() != 0 else 1.0
    return cam, weights.numpy(), conv_outputs.numpy()


def save_gradcam_and_activations(
    img: np.ndarray,
    model,
    title_prefix: str,
    conv_layer_name: str,
    save_dir: Path,
    show: bool = True,
):
    """Generate and save Grad-CAM overlay and top-5 filter activations."""
    save_dir.mkdir(parents=True, exist_ok=True)
    img_batch = np.expand_dims(img, axis=0)
    heatmap, weights, conv_out = make_gradcam_heatmap(img_batch, model, conv_layer_name)

    top_k = np.argsort(np.abs(weights))[::-1][:5]
    print(f"{title_prefix} - Top 5 filters in {conv_layer_name}: {top_k}")

    safe_name = (
        title_prefix.replace(" ", "_")
        .replace("->", "to")
        .replace("#", "")
        .replace("(", "")
        .replace(")", "")
    )

    fig1 = plt.figure(figsize=(6, 3))
    plt.subplot(1, 2, 1)
    plt.imshow(img.squeeze(), cmap="gray")
    plt.title("Original", fontsize=10)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(img.squeeze(), cmap="hot")
    plt.imshow(heatmap, cmap="hot", alpha=0.5)
    plt.title("Grad-CAM", fontsize=10)
    plt.axis("off")

    plt.suptitle(title_prefix, fontsize=11)
    plt.tight_layout()
    plt.savefig(save_dir / f"{safe_name}_gradcam.png", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig1)

    fig2 = plt.figure(figsize=(15, 3))
    for i, idx in enumerate(top_k):
        plt.subplot(1, 5, i + 1)
        plt.imshow(conv_out[:, :, idx], cmap="hot")
        plt.title(f"Filter {idx}", fontsize=9)
        plt.axis("off")

    plt.suptitle(f"{title_prefix} - Top Activations", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_dir / f"{safe_name}_activations.png", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig2)


def plot_tsne_embeddings(
    feature_extractor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_dir: Path,
    n_per_split: int = 50,
    perplexity: float = 12.0,
    learning_rate: float = 40.0,
    seed: int = 42,
    show: bool = True,
):
    """Project CNN dense features into 2D via t-SNE and save figure."""
    save_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)

    train_idx = resample(
        np.arange(len(X_train)),
        replace=False,
        n_samples=min(n_per_split, len(X_train)),
        stratify=y_train,
        random_state=rng,
    )
    test_idx = resample(
        np.arange(len(X_test)),
        replace=False,
        n_samples=min(n_per_split, len(X_test)),
        stratify=y_test,
        random_state=rng,
    )

    X_vis = np.concatenate([X_train[train_idx], X_test[test_idx]], axis=0)
    y_vis = np.concatenate([y_train[train_idx], y_test[test_idx]], axis=0)
    split_vis = np.array([0] * len(train_idx) + [1] * len(test_idx))

    features_vis = feature_extractor.predict(X_vis, verbose=0)
    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, max(5, len(X_vis) // 4)),
        learning_rate=learning_rate,
        metric="euclidean",
        init="pca",
        random_state=seed,
    )
    Z_tsne = tsne.fit_transform(features_vis)

    cm_class = ListedColormap(["red", "blue"])
    markers = np.array(["o", "^"])
    labels_split = ["Train", "Test"]
    labels_class = ["BAD (0)", "GOOD (1)"]

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=120)
    for split in [0, 1]:
        for cls in [0, 1]:
            m = (split_vis == split) & (y_vis == cls)
            ax.scatter(
                Z_tsne[m, 0],
                Z_tsne[m, 1],
                c=[cm_class(cls)],
                marker=markers[split],
                edgecolors="k",
                s=60,
                alpha=0.85,
                label=f"{labels_split[split]}, {labels_class[cls]}",
            )

    ax.set_title(f"t-SNE of Dense Features (perp={perplexity}, n={len(X_vis)})")
    ax.set_xlabel("t-SNE-1")
    ax.set_ylabel("t-SNE-2")
    ax.grid(True, linestyle="--", linewidth=0.5)

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), frameon=True, fontsize=9)
    plt.tight_layout()

    out_path = save_dir / "tsne_dense_train_test.pdf"
    plt.savefig(out_path, dpi=300)
    print(f"Saved t-SNE figure to {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run Grad-CAM and t-SNE interpretability analyses.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODELS_DIR / "cnn_nv_model.keras")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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

    model = load_model(args.model_path)
    feature_extractor = build_feature_extractor(model)

    y_prob_val = model.predict(X_val, verbose=0).ravel()
    y_pred_val = (y_prob_val > 0.5).astype(int)
    first_conv = next(layer.name for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D))

    cases = [
        ("TP True Positive (GOOD -> GOOD)", np.where((y_val == 1) & (y_pred_val == 1))[0][:1]),
        ("TN True Negative (BAD -> BAD)", np.where((y_val == 0) & (y_pred_val == 0))[0][:1]),
        ("FP False Positive (BAD -> GOOD)", np.where((y_val == 0) & (y_pred_val == 1))[0][:1]),
        ("FN False Negative (GOOD -> BAD)", np.where((y_val == 1) & (y_pred_val == 0))[0][:1]),
    ]
    for title, idxs in cases:
        for i, idx in enumerate(idxs):
            save_gradcam_and_activations(
                X_val[idx], model, f"{title} #{i + 1}", first_conv, args.output_dir, show=not args.no_show
            )

    plot_tsne_embeddings(
        feature_extractor, X_train, y_train, X_test, y_test, args.output_dir, show=not args.no_show
    )


if __name__ == "__main__":
    main()
