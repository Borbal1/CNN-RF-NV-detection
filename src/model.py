"""Shared CNN architecture, offline augmentation, and evaluation metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.config import PATCH_SIZE


def build_cnn(input_shape=(PATCH_SIZE, PATCH_SIZE, 1), learning_rate=5e-4) -> Sequential:
    """Build and compile the 2-block CNN used for NV-center patch classification."""
    model = Sequential([
        Conv2D(16, (3, 3), padding="same", input_shape=input_shape),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(2),
        Dropout(0.2),
        Conv2D(32, (3, 3), padding="same"),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(2),
        Dropout(0.2),
        Flatten(name="flatfeatures"),
        Dense(64, activation="relu", name="dense_features"),
        Dropout(0.1),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_feature_extractor(cnn_model: Sequential) -> Model:
    """Return a Keras Model mapping input patches to 64-D dense_features."""
    return Model(
        inputs=cnn_model.input,
        outputs=cnn_model.get_layer("dense_features").output,
    )


def default_callbacks(min_lr: float = 5e-7, verbose: int = 1):
    """Standard learning-rate schedule and early-stopping callbacks."""
    return [
        ReduceLROnPlateau("val_loss", factor=0.5, patience=3, min_lr=min_lr, verbose=verbose),
        EarlyStopping("val_loss", patience=5, restore_best_weights=True, verbose=verbose),
    ]


def augment_training_set(
    X_train: np.ndarray,
    y_train: np.ndarray,
    target_size: int = 10_000,
    brightness_range=(0.8, 1.2),
    seed: int = 57,
):
    """Perform offline data augmentation on the training split up to target_size."""
    need = max(0, target_size - len(X_train))
    if need > 0:
        dg = ImageDataGenerator(
            horizontal_flip=True,
            vertical_flip=True,
            rotation_range=0,
            brightness_range=brightness_range,
            zoom_range=0.05,
        )
        aug_x, aug_y = [], []
        gen = dg.flow(X_train, y_train, batch_size=32, shuffle=False, seed=seed)
        while len(aug_x) < need:
            xb, yb = next(gen)
            aug_x.extend(xb)
            aug_y.extend(yb)
        X_train = np.concatenate([X_train, np.asarray(aug_x)], axis=0)
        y_train = np.concatenate([y_train, np.asarray(aug_y)], axis=0)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_train))
    return X_train[perm], y_train[perm]


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50):
    """Compute ROC/PR curves, AUC scores, confusion matrix, and scalar metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)

    return {
        "fpr": fpr,
        "tpr": tpr,
        "rocauc": auc(fpr, tpr),
        "rec": rec_curve,
        "prec": prec_curve,
        "prauc": auc(rec_curve, prec_curve),
        "cm": confusion_matrix(y_true, y_pred),
        "acc": accuracy_score(y_true, y_pred),
        "prec_s": precision_score(y_true, y_pred, zero_division=0),
        "rec_s": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
