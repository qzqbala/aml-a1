"""Sanity test: the B1 model must overfit a tiny batch (synthetic stand-in;
in the notebook this runs on 32 real GTSRB images)."""
import numpy as np

from aml import SEED
from aml.model import build_b1_model
from aml.optim import Adam
from aml.trainer import train

rng = np.random.default_rng(SEED)
X = rng.standard_normal((32, 3072))
y = rng.integers(0, 43, 32)
model = build_b1_model(3072, 160, p_drop=0.0, reg=0.0, seed=SEED)
hist = train(model, Adam(model.params(), lr=1e-2), X, y, X, y,
             epochs=20, batch_size=8, seed=SEED, verbose=False)
print("train acc per epoch:", [round(a, 2) for a in hist["train_acc"]])
assert hist["train_acc"][-1] == 1.0
print("overfit OK")
