"""Train and evaluate a proof-of-concept CNN on synthetic NV-center cutouts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from src.config import DEFAULT_OUTPUT_DIR
from src.synthetic.data_generation import generate_dataset


def build_synthetic_cnn(input_shape=(29, 29, 1)) -> Sequential:
    model = Sequential([
        Conv2D(16, (3, 3), activation="relu", input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train proof-of-concept CNN on synthetic NV cutouts.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    model = build_synthetic_cnn()
    model.summary()

    X_train, y_train = generate_dataset(n_good=200, n_bad=500, size=29)
    X_val, y_val = generate_dataset(n_good=1000, n_bad=1000, size=29)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=32,
        verbose=1,
    )

    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    epochs = range(1, len(loss) + 1)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, loss, "b-", label="Train Loss")
    ax1.plot(epochs, val_loss, "b--", label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="b")
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.set_ylim(0, 1)

    ax2 = ax1.twinx()
    ax2.plot(epochs, acc, "r-", label="Train Acc")
    ax2.plot(epochs, val_acc, "r--", label="Val Acc")
    ax2.set_ylabel("Accuracy", color="r")
    ax2.tick_params(axis="y", labelcolor="r")
    ax2.set_ylim(0, 1)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=2)

    plt.title("Synthetic Proof-of-Concept Training History")
    fig.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "synthetic_training_history.pdf"
    plt.savefig(out_file, bbox_inches="tight")
    print(f"Saved training curve to {out_file}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
