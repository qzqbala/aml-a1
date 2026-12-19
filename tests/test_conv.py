"""Gradient checks for Conv2d (several padding/stride settings) and MaxPool2d.

Run: python -m tests.test_conv
"""
import numpy as np

from aml import SEED
from aml.conv import Conv2d, MaxPool2d, Flatten
from aml.gradcheck import check_layer


def main():
    rng = np.random.default_rng(SEED)
    ok = True
    X = rng.standard_normal((2, 3, 7, 7))
    for k, s, p in [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 2, 2), (1, 1, 0)]:
        print(f"--- Conv2d k={k} stride={s} padding={p} ---")
        ok &= check_layer(Conv2d(3, 4, k, rng, stride=s, padding=p), X, rng)

    for k, s in [(2, 2), (3, 2)]:
        print(f"--- MaxPool2d k={k} stride={s} ---")
        ok &= check_layer(MaxPool2d(k, s), rng.standard_normal((2, 3, 8, 8)), rng)

    print("--- Flatten ---")
    ok &= check_layer(Flatten(), X, rng)
    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    main()
