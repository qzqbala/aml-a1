"""Numerical gradient checking with central differences."""
import numpy as np


def rel_error(a, b, eps=1e-12):
    return np.abs(a - b) / np.maximum(eps, np.abs(a) + np.abs(b))


def numeric_grad(f, x, h=1e-5):
    """Central difference of scalar f() w.r.t. array x (modified in place)."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + h
        fp = f()
        x[i] = old - h
        fm = f()
        x[i] = old
        grad[i] = (fp - fm) / (2 * h)
    return grad


def check(analytic, numeric, name, tol=1e-5, zero_tol=1e-8):
    """Max relative error over entries whose gradient is not ~0."""
    nz = (np.abs(analytic) > zero_tol) | (np.abs(numeric) > zero_tol)
    err = rel_error(analytic[nz], numeric[nz]).max() if nz.any() else 0.0
    ok = err < tol
    print(f"{name:35s} max rel err = {err:.2e}  {'OK' if ok else 'FAIL'}")
    return ok


def check_layer(layer, X, rng, tol=1e-5):
    """Check dX and every parameter gradient of one layer.

    Uses the scalar loss L = sum(out * R) with a fixed random R,
    so the upstream gradient is R.
    """
    out = layer.forward(X)
    R = rng.standard_normal(out.shape)
    loss = lambda: np.sum(layer.forward(X) * R)

    for p in layer.params().values():
        p.zero_grad()
    layer.forward(X)
    dX = layer.backward(R)
    ok = check(dX, numeric_grad(loss, X), f"{type(layer).__name__}.dX", tol)
    for name, p in layer.params().items():
        ok &= check(p.grad, numeric_grad(loss, p.value), f"{type(layer).__name__}.{name}", tol)
    return ok


def check_model(model, X, y, tol=1e-5):
    loss_fn = lambda: model.compute_loss_and_gradients(X, y)
    loss_fn()
    analytic = {k: p.grad.copy() for k, p in model.params().items()}
    ok = True
    for k, p in model.params().items():
        ok &= check(analytic[k], numeric_grad(loss_fn, p.value), f"model {k}", tol)
    return ok, analytic
