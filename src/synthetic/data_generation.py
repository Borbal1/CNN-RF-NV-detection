"""Synthetic NV-center vs. non-NV artifact patch generator for proof-of-concept experiments."""

import numpy as np


def generate_random_nv_cutout(
    size: int = 29,
    amplitude_range=(0.5, 1.0),
    sigma_range=(3.0, 5.0),
    offset_range=(-1.0, 1.0),
) -> np.ndarray:
    """Generate a synthetic circular 2D Gaussian NV-center cutout with noisy background gradient."""
    center = size // 2
    amplitude = np.random.uniform(*amplitude_range)
    sigma = np.random.uniform(*sigma_range)
    offset_x = np.random.uniform(*offset_range)
    offset_y = np.random.uniform(*offset_range)

    x = np.arange(size)
    y = np.arange(size)
    xx, yy = np.meshgrid(x, y)
    gauss = amplitude * np.exp(
        -((xx - center - offset_x) ** 2 + (yy - center - offset_y) ** 2) / (2 * sigma**2)
    )

    background = np.random.normal(loc=0.1, scale=0.03, size=(size, size))
    gradient = np.linspace(0, 0.1, size).reshape(-1, 1)
    return np.clip(gauss + background + gradient, 0.0, 1.0).astype(np.float32)


def generate_fake_nv_cutout(size: int = 29) -> np.ndarray:
    """Generate a synthetic non-NV background/elliptical-artifact cutout."""
    cutout = np.random.normal(loc=0.10, scale=0.05, size=(size, size)).astype(np.float32)

    if np.random.rand() > 0.05:
        center = size // 2
        amp = np.random.uniform(0.4, 0.9)
        sigma_x = np.random.uniform(3.0, 5.0)
        sigma_y = sigma_x * np.random.uniform(0.9, 1.1)
        theta = np.random.uniform(-np.pi / 6, np.pi / 6)

        dx = np.random.uniform(-2.0, 2.0)
        dy = np.random.uniform(-2.0, 2.0)

        x = np.arange(size) - (center + dx)
        y = np.arange(size) - (center + dy)
        xx, yy = np.meshgrid(x, y)

        xr = xx * np.cos(theta) + yy * np.sin(theta)
        yr = -xx * np.sin(theta) + yy * np.cos(theta)

        blob = amp * np.exp(-(xr**2 / (2 * sigma_x**2) + yr**2 / (2 * sigma_y**2)))
        cutout += blob

    return np.clip(cutout, 0.0, 1.0)


def generate_dataset(n_good: int = 1000, n_bad: int = 1000, size: int = 29):
    """Generate a shuffled synthetic dataset of shape (N, size, size, 1) and binary labels."""
    X, y = [], []

    for _ in range(n_good):
        X.append(generate_random_nv_cutout(size)[..., np.newaxis])
        y.append(1)

    for _ in range(n_bad):
        X.append(generate_fake_nv_cutout(size)[..., np.newaxis])
        y.append(0)

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.uint8)

    indices = np.arange(len(X_arr))
    np.random.shuffle(indices)
    return X_arr[indices], y_arr[indices]
