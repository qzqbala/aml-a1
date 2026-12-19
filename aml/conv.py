"""Convolution layers for Part B2 (NumPy only). Layout: NCHW, like PyTorch.

im2col: every output pixel's receptive field becomes one row of a matrix,
so the convolution is a single matrix product. The only Python loops are
over the k*k kernel offsets, never over pixels.
"""
import numpy as np

from .layers import Layer, Param


def _out_size(n, k, stride, pad):
    return (n + 2 * pad - k) // stride + 1


def im2col(Xp, k, stride, Ho, Wo):
    """Xp: padded input (N, C, H, W) -> cols (N, C, k, k, Ho, Wo).

    cols[:, :, i, j] holds, for every output pixel, the input value at
    kernel offset (i, j): a strided slice of the padded input.
    """
    N, C = Xp.shape[:2]
    cols = np.empty((N, C, k, k, Ho, Wo), dtype=Xp.dtype)
    for i in range(k):
        for j in range(k):
            cols[:, :, i, j] = Xp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride]
    return cols


def col2im(dcols, shape_p, k, stride, Ho, Wo):
    """Inverse of im2col for gradients: overlapping windows ADD up."""
    dXp = np.zeros(shape_p, dtype=dcols.dtype)
    for i in range(k):
        for j in range(k):
            dXp[:, :, i:i + stride * Ho:stride, j:j + stride * Wo:stride] += dcols[:, :, i, j]
    return dXp


class Conv2d(Layer):
    def __init__(self, in_c, out_c, k, rng, stride=1, padding=0):
        self.k, self.stride, self.pad = k, stride, padding
        fan_in = in_c * k * k
        self.W = Param(rng.standard_normal((out_c, in_c, k, k)) * np.sqrt(2.0 / fan_in))
        self.B = Param(np.zeros(out_c))

    def forward(self, X):
        N, C, H, W = X.shape
        k, s, p = self.k, self.stride, self.pad
        Ho, Wo = _out_size(H, k, s, p), _out_size(W, k, s, p)
        Xp = np.pad(X, ((0, 0), (0, 0), (p, p), (p, p)))
        cols = im2col(Xp, k, s, Ho, Wo)                              # (N,C,k,k,Ho,Wo)
        # rows = output pixels (N*Ho*Wo), columns = receptive field (C*k*k)
        self.cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, -1)
        self.cache = (Xp.shape, Ho, Wo, N)
        F = self.W.value.shape[0]
        out = self.cols @ self.W.value.reshape(F, -1).T + self.B.value  # (N*Ho*Wo, F)
        return out.reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)

    def backward(self, dY):
        shape_p, Ho, Wo, N = self.cache
        F, C, k, _ = self.W.value.shape
        dY2 = dY.transpose(0, 2, 3, 1).reshape(-1, F)               # (N*Ho*Wo, F)
        # same three formulas as the FC layer (Part A2.2), on im2col rows
        self.W.grad += (dY2.T @ self.cols).reshape(self.W.value.shape)
        self.B.grad += dY2.sum(axis=0)
        dcols = dY2 @ self.W.value.reshape(F, -1)                   # (N*Ho*Wo, C*k*k)
        dcols = dcols.reshape(N, Ho, Wo, C, k, k).transpose(0, 3, 4, 5, 1, 2)
        dXp = col2im(dcols, shape_p, k, self.stride, Ho, Wo)
        p = self.pad
        return dXp[:, :, p:shape_p[2] - p, p:shape_p[3] - p]

    def params(self):
        return {"W": self.W, "B": self.B}


class MaxPool2d(Layer):
    def __init__(self, k, stride=None):
        self.k = k
        self.stride = stride or k

    def forward(self, X):
        N, C, H, W = X.shape
        k, s = self.k, self.stride
        Ho, Wo = _out_size(H, k, s, 0), _out_size(W, k, s, 0)
        win = im2col(X, k, s, Ho, Wo).reshape(N, C, k * k, Ho, Wo)
        self.argmax = win.argmax(axis=2)        # which element of each window won
        self.cache = (X.shape, Ho, Wo)
        return np.take_along_axis(win, self.argmax[:, :, None], axis=2)[:, :, 0]

    def backward(self, dY):
        shape, Ho, Wo = self.cache
        N, C = shape[:2]
        k = self.k
        # gradient goes only to the max element of each window
        dwin = np.zeros((N, C, k * k, Ho, Wo), dtype=dY.dtype)
        np.put_along_axis(dwin, self.argmax[:, :, None], dY[:, :, None], axis=2)
        return col2im(dwin.reshape(N, C, k, k, Ho, Wo), shape, k, self.stride, Ho, Wo)


class Flatten(Layer):
    def forward(self, X):
        self.shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, dY):
        return dY.reshape(self.shape)
