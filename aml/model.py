"""Sequential model with softmax cross-entropy and L2 on weight matrices."""
import numpy as np

from .layers import (FullyConnected, ReLU, Dropout, BatchNorm1d,
                     softmax_with_cross_entropy, l2_regularization)


class Sequential:
    def __init__(self, layers, reg=0.0):
        self.layers = layers
        self.reg = reg

    def params(self):
        out = {}
        for i, layer in enumerate(self.layers):
            for name, p in layer.params().items():
                out[f"{i}.{type(layer).__name__}.{name}"] = p
        return out

    def train(self):
        for l in self.layers:
            l.train()

    def eval(self):
        for l in self.layers:
            l.eval()

    def zero_grad(self):
        for p in self.params().values():
            p.zero_grad()

    def forward(self, X):
        for l in self.layers:
            X = l.forward(X)
        return X

    def backward(self, dY):
        for l in reversed(self.layers):
            dY = l.backward(dY)
        return dY

    def compute_loss_and_gradients(self, X, y):
        """Forward + backward on one batch. Gradients are reset first."""
        self.zero_grad()
        logits = self.forward(X)
        loss, dlogits = softmax_with_cross_entropy(logits, y)
        self.backward(dlogits)
        if self.reg > 0:  # L2 on weight matrices only, not on biases / BN params
            for name, p in self.params().items():
                if name.endswith(".W"):
                    l2_loss, l2_grad = l2_regularization(p.value, self.reg)
                    loss += l2_loss
                    p.grad += l2_grad
        return loss

    def predict(self, X, batch_size=1024):
        self.eval()
        preds = [self.forward(X[i:i + batch_size]).argmax(axis=1)
                 for i in range(0, len(X), batch_size)]
        return np.concatenate(preds)


def to_dtype(model, dtype):
    """Cast all parameters (and BN running stats) to dtype, e.g. float32 for speed."""
    for p in model.params().values():
        p.value = p.value.astype(dtype)
        p.grad = np.zeros_like(p.value)
    for l in model.layers:
        if isinstance(l, BatchNorm1d):
            l.running_mean = l.running_mean.astype(dtype)
            l.running_var = l.running_var.astype(dtype)
    return model


def build_cnn(n_classes=43, p_drop=0.4, reg=1e-4, seed=0, c=(32, 64, 128), hidden=256):
    """B2 CNN: 3 x [Conv3x3(pad 1) - ReLU - MaxPool2] -> FC -> BN -> ReLU -> Dropout -> FC.

    32x32x3 -> 16x16x32 -> 8x8x64 -> 4x4x128 -> 256 -> 43
    """
    from .conv import Conv2d, MaxPool2d, Flatten
    rng = np.random.default_rng(seed)
    layers, in_c = [], 3
    for out_c in c:
        layers += [Conv2d(in_c, out_c, 3, rng, padding=1), ReLU(), MaxPool2d(2)]
        in_c = out_c
    side = 32 // 2 ** len(c)
    layers += [Flatten(),
               FullyConnected(in_c * side * side, hidden, rng), BatchNorm1d(hidden), ReLU(),
               Dropout(p_drop, rng), FullyConnected(hidden, n_classes, rng)]
    return to_dtype(Sequential(layers, reg=reg), np.float32)


def build_b1_model(n_in, H, n_classes=43, p_drop=0.3, reg=1e-4, seed=0):
    """FC(H) -> BN -> ReLU -> Dropout -> FC(H) -> BN -> ReLU -> FC(43)."""
    rng = np.random.default_rng(seed)
    return Sequential([
        FullyConnected(n_in, H, rng), BatchNorm1d(H), ReLU(), Dropout(p_drop, rng),
        FullyConnected(H, H, rng), BatchNorm1d(H), ReLU(),
        FullyConnected(H, n_classes, rng),
    ], reg=reg)
