"""Data augmentation in NumPy, vectorised over the batch. Input/Output: (N, C, H, W).

No horizontal flips: many signs are not mirror-symmetric (turn left vs right,
digits on speed limits), so a flip would change the class.
"""
import numpy as np


def random_shift(X, rng, max_shift=3):
    """Translate every image by its own random (dy, dx) in [-max_shift, max_shift],
    filling with edge pixels. One fancy-indexing call for the whole batch."""
    N, C, H, W = X.shape
    m = max_shift
    Xp = np.pad(X, ((0, 0), (0, 0), (m, m), (m, m)), mode="edge")
    oy = rng.integers(0, 2 * m + 1, N)
    ox = rng.integers(0, 2 * m + 1, N)
    rows = oy[:, None] + np.arange(H)                # (N, H)
    cols = ox[:, None] + np.arange(W)                # (N, W)
    n = np.arange(N)[:, None, None, None]
    c = np.arange(C)[None, :, None, None]
    return Xp[n, c, rows[:, None, :, None], cols[:, None, None, :]]


def random_brightness_contrast(X, rng, b=0.2, c=0.2):
    """x -> x * contrast + brightness, per image (inputs are standardised)."""
    N = X.shape[0]
    contrast = rng.uniform(1 - c, 1 + c, (N, 1, 1, 1)).astype(X.dtype)
    bright = rng.uniform(-b, b, (N, 1, 1, 1)).astype(X.dtype)
    return X * contrast + bright


def augment(X, rng):
    return random_brightness_contrast(random_shift(X, rng), rng)
