"""B2.2: our Conv2d vs torch.nn.functional.conv2d, outputs and gradients to 1e-6.

Run: python -m tests.test_conv_torch
"""
import numpy as np
import torch
import torch.nn.functional as F

from aml import SEED
from aml.conv import Conv2d


def compare(N, C, H, W, out_c, k, stride, pad, rng):
    conv = Conv2d(C, out_c, k, rng, stride=stride, padding=pad)
    X = rng.standard_normal((N, C, H, W))

    out = conv.forward(X)
    G = rng.standard_normal(out.shape)            # upstream gradient
    dX = conv.backward(G)

    Xt = torch.tensor(X, requires_grad=True)
    Wt = torch.tensor(conv.W.value, requires_grad=True)
    Bt = torch.tensor(conv.B.value, requires_grad=True)
    out_t = F.conv2d(Xt, Wt, Bt, stride=stride, padding=pad)
    out_t.backward(torch.tensor(G))

    errs = {
        "out": np.abs(out - out_t.detach().numpy()).max(),
        "dX": np.abs(dX - Xt.grad.numpy()).max(),
        "dW": np.abs(conv.W.grad - Wt.grad.numpy()).max(),
        "dB": np.abs(conv.B.grad - Bt.grad.numpy()).max(),
    }
    ok = all(e < 1e-6 for e in errs.values())
    desc = f"N={N} C={C} {H}x{W} F={out_c} k={k} s={stride} p={pad}"
    print(f"{desc:40s} " + "  ".join(f"{n}={e:.1e}" for n, e in errs.items())
          + ("  OK" if ok else "  FAIL"))
    return ok


def main():
    rng = np.random.default_rng(SEED)
    ok = True
    for cfg in [(4, 3, 32, 32, 16, 3, 1, 1), (4, 3, 32, 32, 8, 5, 2, 2),
                (2, 16, 15, 13, 32, 3, 2, 0), (3, 8, 9, 9, 4, 1, 1, 0),
                (2, 3, 10, 10, 6, 4, 3, 1)]:
        ok &= compare(*cfg, rng)
    print("\nALL MATCH to 1e-6" if ok else "\nMISMATCH")


if __name__ == "__main__":
    main()
