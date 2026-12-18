"""B1 final run on GTSRB: train, curves, save weights, test once at the end.

python run_b1.py
"""
import os
import time
import numpy as np

from aml import SEED, H
from aml.data import load_gtsrb, track_split, to_float
from aml.model import build_b1_model
from aml.optim import Adam, CosineLR
from aml.trainer import train, accuracy, log_run
from aml.io import save_model
from aml.plots import plot_history

os.makedirs("logs", exist_ok=True)
os.makedirs("figures", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

Xtr_u8, ytr, ttr, Xte_u8, yte = load_gtsrb()
print("train", Xtr_u8.shape, "test", Xte_u8.shape, "tracks", len(np.unique(ttr)))

tr_idx, va_idx = track_split(ttr, ytr, 0.2, SEED)
Xtr, mean, std = to_float(Xtr_u8[tr_idx])
Xva, _, _ = to_float(Xtr_u8[va_idx], mean, std)
Xtr, Xva = Xtr.reshape(len(Xtr), -1), Xva.reshape(len(Xva), -1)
np.savez("checkpoints/norm_stats.npz", mean=mean, std=std)

hp = dict(H=H, p_drop=0.3, reg=1e-4, lr=1e-3, batch=128, epochs=25,
          optimizer="adam", schedule="cosine", split="track")
model = build_b1_model(3072, H, p_drop=hp["p_drop"], reg=hp["reg"], seed=SEED)
opt = Adam(model.params(), lr=hp["lr"])
t0 = time.time()
hist = train(model, opt, Xtr, ytr[tr_idx], Xva, ytr[va_idx], hp["epochs"], hp["batch"],
             SEED, scheduler=CosineLR(opt, hp["epochs"]))
train_time = time.time() - t0

save_model(model, "checkpoints/b1_mlp.npz")
np.save("logs/b1_history.npy", hist)
plot_history(hist, f"B1 MLP (H={H})", "figures/b1_curves.png")

# Test set: touched once, for the final number only
Xte, _, _ = to_float(Xte_u8, mean, std)
test_acc = accuracy(model, Xte.reshape(len(Xte), -1), yte)
print(f"TEST accuracy: {test_acc:.4f}")

log_run("b1_mlp_final", "B1", hp, hp["epochs"], hist["train_acc"][-1], hist["val_acc"][-1],
        train_time, test_acc=test_acc, notes="final B1 model")
