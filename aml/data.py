"""GTSRB loading, 32x32 resizing, caching, and the track-based split."""
import os
import re
import numpy as np

CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "gtsrb32.npz")


def _track_id(path, label):
    # torchvision train files look like .../Training/00012/00005_00029.ppm
    # -> class 12, track 5, frame 29. Track numbers repeat across classes,
    # so the unique track key is (class, track).
    m = re.match(r"(\d+)_(\d+)\.ppm$", os.path.basename(path))
    return label * 10000 + int(m.group(1))


def load_gtsrb(root="data", size=32):
    """Returns X_train (N,32,32,3 uint8), y_train, tracks_train, X_test, y_test."""
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return tuple(d[k] for k in ["Xtr", "ytr", "ttr", "Xte", "yte"])

    from torchvision.datasets import GTSRB
    from PIL import Image

    def load(split):
        ds = GTSRB(root=root, split=split, download=True)
        X = np.empty((len(ds._samples), size, size, 3), np.uint8)
        y = np.empty(len(ds._samples), np.int64)
        tracks = np.full(len(ds._samples), -1, np.int64)
        for i, (path, label) in enumerate(ds._samples):
            X[i] = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR))
            y[i] = label
            if split == "train":
                tracks[i] = _track_id(path, label)
        return X, y, tracks

    Xtr, ytr, ttr = load("train")
    Xte, yte, _ = load("test")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, Xtr=Xtr, ytr=ytr, ttr=ttr, Xte=Xte, yte=yte)
    return Xtr, ytr, ttr, Xte, yte


def track_split(tracks, y, val_frac, seed):
    """Whole tracks go to validation; stratified per class so every class
    keeps tracks on both sides."""
    rng = np.random.default_rng(seed)
    val_tracks = []
    for c in np.unique(y):
        ts = np.unique(tracks[y == c])
        rng.shuffle(ts)
        n_val = max(1, int(round(val_frac * len(ts))))
        val_tracks.extend(ts[:n_val])
    is_val = np.isin(tracks, val_tracks)
    return np.where(~is_val)[0], np.where(is_val)[0]


def random_split(n, val_frac, seed):
    """The naive split, only to show how optimistic it is."""
    idx = np.random.default_rng(seed).permutation(n)
    n_val = int(round(val_frac * n))
    return idx[n_val:], idx[:n_val]


def to_float(X, mean=None, std=None):
    """uint8 images -> standardised float32, per-channel stats from train."""
    X = X.astype(np.float32) / 255.0
    if mean is None:
        mean = X.mean(axis=(0, 1, 2))
        std = X.std(axis=(0, 1, 2))
    return (X - mean) / std, mean, std
