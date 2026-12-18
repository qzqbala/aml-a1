"""Optimisers and learning-rate schedules."""
import numpy as np


class SGDMomentum:
    """v = mu * v - lr * g;  w += v."""

    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params, self.lr, self.mu = params, lr, momentum
        self.v = {k: np.zeros_like(p.value) for k, p in params.items()}

    def step(self):
        for k, p in self.params.items():
            self.v[k] = self.mu * self.v[k] - self.lr * p.grad
            p.value += self.v[k]


class Adam:
    """Adam with bias correction (Kingma & Ba, 2015)."""

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params, self.lr = params, lr
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = {k: np.zeros_like(p.value) for k, p in params.items()}
        self.v = {k: np.zeros_like(p.value) for k, p in params.items()}
        self.t = 0

    def step(self):
        self.t += 1
        for k, p in self.params.items():
            g = p.grad
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            m_hat = self.m[k] / (1 - self.b1 ** self.t)  # bias correction:
            v_hat = self.v[k] / (1 - self.b2 ** self.t)  # m, v start at 0
            p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class StepLR:
    """Multiply lr by gamma every step_size epochs."""

    def __init__(self, optimizer, step_size, gamma=0.5):
        self.opt, self.step_size, self.gamma = optimizer, step_size, gamma
        self.base_lr = optimizer.lr

    def step(self, epoch):
        self.opt.lr = self.base_lr * self.gamma ** (epoch // self.step_size)


class CosineLR:
    def __init__(self, optimizer, total_epochs, min_lr=0.0):
        self.opt, self.T, self.min_lr = optimizer, total_epochs, min_lr
        self.base_lr = optimizer.lr

    def step(self, epoch):
        self.opt.lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1 + np.cos(np.pi * epoch / self.T))
