"""Layers for the NumPy neural-network library (Part B1).

Every layer has
    forward(X)   -> output, caches what backward needs
    backward(dY) -> dX, and ADDS parameter gradients into Param.grad
    params()     -> dict name -> Param
Gradients are accumulated (+=), so the training loop must call zero_grad().
"""
import numpy as np


class Param:
    """A trainable parameter: its value and the accumulated gradient."""

    def __init__(self, value):
        self.value = value
        self.grad = np.zeros_like(value)

    def zero_grad(self):
        self.grad[...] = 0.0


class Layer:
    training = True

    def params(self):
        return {}

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class FullyConnected(Layer):
    """Z = X W + b.  X: (N, n_in), W: (n_in, n_out), b: (1, n_out)."""

    def __init__(self, n_in, n_out, rng):
        # He initialisation: keeps the variance of activations stable under ReLU
        self.W = Param(rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in))
        self.B = Param(np.zeros((1, n_out)))
        self.X = None

    def forward(self, X):
        self.X = X
        return X @ self.W.value + self.B.value

    def backward(self, dZ):
        # Part A2.2: dL/dW = X^T G, dL/db = 1^T G, dL/dX = G W^T
        self.W.grad += self.X.T @ dZ
        self.B.grad += dZ.sum(axis=0, keepdims=True)
        return dZ @ self.W.value.T

    def params(self):
        return {"W": self.W, "B": self.B}


class ReLU(Layer):
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dY):
        return dY * self.mask


class Dropout(Layer):
    """Inverted dropout: scale by 1/(1-p) in training, identity in eval."""

    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.mask = None
        self.fixed_mask = False  # gradient check: reuse the same mask

    def forward(self, X):
        if not self.training or self.p == 0:
            self.mask = None
            return X
        if not (self.fixed_mask and self.mask is not None and self.mask.shape == X.shape):
            self.mask = ((self.rng.random(X.shape) >= self.p) / (1.0 - self.p)).astype(X.dtype)
        return X * self.mask

    def backward(self, dY):
        return dY if self.mask is None else dY * self.mask


class BatchNorm1d(Layer):
    """Batch statistics in training, running statistics in evaluation."""

    def __init__(self, n, momentum=0.1, eps=1e-5):
        self.gamma = Param(np.ones((1, n)))
        self.beta = Param(np.zeros((1, n)))
        self.momentum, self.eps = momentum, eps
        self.running_mean = np.zeros((1, n))
        self.running_var = np.ones((1, n))

    def forward(self, X):
        if self.training:
            mu = X.mean(axis=0, keepdims=True)
            var = X.var(axis=0, keepdims=True)  # biased variance, as in the formula
            m = self.momentum
            N = X.shape[0]
            self.running_mean = ((1 - m) * self.running_mean + m * mu).astype(X.dtype)
            self.running_var = ((1 - m) * self.running_var + m * var * N / max(N - 1, 1)).astype(X.dtype)
        else:
            mu, var = self.running_mean, self.running_var
        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.xhat = (X - mu) * self.inv_std
        return self.gamma.value * self.xhat + self.beta.value

    def backward(self, dY):
        self.gamma.grad += (dY * self.xhat).sum(axis=0, keepdims=True)
        self.beta.grad += dY.sum(axis=0, keepdims=True)
        dxhat = dY * self.gamma.value
        if not self.training:  # statistics are constants in eval mode
            return dxhat * self.inv_std
        N = dY.shape[0]
        # Part A2.3, single vectorised formula:
        # dx = (1/N) * inv_std * (N*dxhat - sum(dxhat) - xhat * sum(dxhat*xhat))
        return (self.inv_std / N) * (
            N * dxhat
            - dxhat.sum(axis=0, keepdims=True)
            - self.xhat * (dxhat * self.xhat).sum(axis=0, keepdims=True)
        )

    def params(self):
        return {"gamma": self.gamma, "beta": self.beta}


def softmax_with_cross_entropy(logits, y):
    """Mean cross-entropy over the batch and its gradient w.r.t. logits.

    Numerically stable: subtract the row max before exp, and compute
    log-softmax directly instead of log(softmax).
    """
    N = logits.shape[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(N), y].mean()
    probs = np.exp(log_probs)
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0  # Part A2.1: p - e_y
    return loss, dlogits / N


def l2_regularization(W, reg_strength):
    """loss = reg * ||W||^2, grad = 2 * reg * W."""
    return reg_strength * np.sum(W ** 2), 2.0 * reg_strength * W
