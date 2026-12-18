"""Save / load model weights (incl. BatchNorm running statistics)."""
import numpy as np

from .layers import BatchNorm1d


def save_model(model, path):
    arrays = {k: p.value for k, p in model.params().items()}
    for i, l in enumerate(model.layers):
        if isinstance(l, BatchNorm1d):
            arrays[f"{i}.running_mean"] = l.running_mean
            arrays[f"{i}.running_var"] = l.running_var
    np.savez(path, **arrays)


def load_model(model, path):
    d = np.load(path)
    for k, p in model.params().items():
        p.value[...] = d[k]
    for i, l in enumerate(model.layers):
        if isinstance(l, BatchNorm1d):
            l.running_mean = d[f"{i}.running_mean"]
            l.running_var = d[f"{i}.running_var"]
    return model
