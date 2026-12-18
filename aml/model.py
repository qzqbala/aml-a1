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


def build_b1_model(n_in, H, n_classes=43, p_drop=0.3, reg=1e-4, seed=0):
    """FC(H) -> BN -> ReLU -> Dropout -> FC(H) -> BN -> ReLU -> FC(43)."""
    rng = np.random.default_rng(seed)
    return Sequential([
        FullyConnected(n_in, H, rng), BatchNorm1d(H), ReLU(), Dropout(p_drop, rng),
        FullyConnected(H, H, rng), BatchNorm1d(H), ReLU(),
        FullyConnected(H, n_classes, rng),
    ], reg=reg)
