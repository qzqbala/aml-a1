"""Gradient checks for every B1 layer and the full model (float64).

Run: python -m tests.test_gradients
"""
import numpy as np

from aml import SEED
from aml.layers import FullyConnected, ReLU, Dropout, BatchNorm1d, softmax_with_cross_entropy
from aml.model import build_b1_model
from aml.gradcheck import check_layer, check_model, numeric_grad, check


def main():
    rng = np.random.default_rng(SEED)
    ok = True
    X = rng.standard_normal((8, 6))

    print("--- layers ---")
    ok &= check_layer(FullyConnected(6, 5, rng), X, rng)
    # keep inputs away from 0 so the ReLU kink does not break finite differences
    Xr = X + np.sign(X) * 0.1
    ok &= check_layer(ReLU(), Xr, rng)

    drop = Dropout(0.5, rng)
    drop.fixed_mask = True  # same mask on every forward during the check
    ok &= check_layer(drop, X, rng)

    bn = BatchNorm1d(6)
    bn.gamma.value = rng.standard_normal((1, 6))
    bn.beta.value = rng.standard_normal((1, 6))
    ok &= check_layer(bn, X, rng)
    bn.eval()
    ok &= check_layer(bn, X, rng)

    print("--- softmax cross-entropy ---")
    logits = rng.standard_normal((8, 5))
    y = rng.integers(0, 5, 8)
    _, dl = softmax_with_cross_entropy(logits, y)
    ok &= check(dl, numeric_grad(lambda: softmax_with_cross_entropy(logits, y)[0], logits), "softmax_ce.dlogits")
    big = np.array([[1000.0, 0.0, -1000.0]])
    loss, _ = softmax_with_cross_entropy(big, np.array([2]))
    print(f"stability: loss on logits +-1000 = {loss:.1f} (finite: {np.isfinite(loss)})")

    print("--- full B1 model ---")
    model = build_b1_model(n_in=6, H=10, n_classes=4, p_drop=0.3, reg=1e-3, seed=SEED)
    for l in model.layers:
        if isinstance(l, Dropout):
            l.fixed_mask = True
    Xm = rng.standard_normal((16, 6))
    ym = rng.integers(0, 4, 16)
    model_ok, grads = check_model(model, Xm, ym)
    ok &= model_ok

    print("--- exactly-zero gradients ---")
    # A bias right before BatchNorm is cancelled by the mean subtraction
    # (x + b - mean(x + b) = x - mean(x)), so its true gradient is 0;
    # in float64 only rounding noise ~1e-17 is left.
    for k, g in grads.items():
        print(f"{k:28s} max |grad| = {np.abs(g).max():.2e}")
    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    main()
