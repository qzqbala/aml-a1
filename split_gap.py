"""How optimistic is a random split? Same model, same budget, two splits.

python split_gap.py
"""
import time
import numpy as np

from aml import SEED, H
from aml.data import load_gtsrb, track_split, random_split, to_float
from aml.model import build_b1_model
from aml.optim import Adam, CosineLR
from aml.trainer import train, log_run

EPOCHS = 10
Xtr_u8, ytr, ttr, _, _ = load_gtsrb()

splits = {
    "random": random_split(len(ytr), 0.2, SEED),
    "track": track_split(ttr, ytr, 0.2, SEED),
}
results = {}
for name, (tr_idx, va_idx) in splits.items():
    shared = np.intersect1d(ttr[tr_idx], ttr[va_idx]).size
    print(f"\n=== {name} split: {len(tr_idx)} train / {len(va_idx)} val, "
          f"tracks on both sides: {shared}")
    Xtr, mean, std = to_float(Xtr_u8[tr_idx])
    Xva, _, _ = to_float(Xtr_u8[va_idx], mean, std)
    Xtr, Xva = Xtr.reshape(len(Xtr), -1), Xva.reshape(len(Xva), -1)

    hp = dict(H=H, p_drop=0.3, reg=1e-4, lr=1e-3, batch=128, epochs=EPOCHS, split=name)
    model = build_b1_model(3072, H, p_drop=0.3, reg=1e-4, seed=SEED)
    opt = Adam(model.params(), lr=1e-3)
    t0 = time.time()
    hist = train(model, opt, Xtr, ytr[tr_idx], Xva, ytr[va_idx], EPOCHS, 128, SEED,
                 scheduler=CosineLR(opt, EPOCHS))
    results[name] = hist["val_acc"][-1]
    log_run(f"split_gap_{name}", "split gap", hp, EPOCHS, hist["train_acc"][-1],
            hist["val_acc"][-1], time.time() - t0, notes=f"shared tracks={shared}")

gap = results["random"] - results["track"]
print(f"\nval acc random split: {results['random']:.4f}")
print(f"val acc track split:  {results['track']:.4f}")
print(f"gap: {gap * 100:.2f} percentage points")
