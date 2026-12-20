"""B2.3: CNN from scratch in NumPy on GTSRB, with NumPy augmentation.

python run_b2.py            (full run)
python run_b2.py --epochs 1 (quick timing check)
"""
import argparse
import os
import time
import numpy as np

from aml import SEED
from aml.data import load_gtsrb, track_split, to_float
from aml.model import build_cnn
from aml.optim import Adam, CosineLR
from aml.augment import augment
from aml.trainer import train, accuracy, log_run
from aml.io import save_model
from aml.plots import plot_history

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=12)
args = ap.parse_args()
for d in ["logs", "figures", "checkpoints"]:
    os.makedirs(d, exist_ok=True)

Xtr_u8, ytr, ttr, Xte_u8, yte = load_gtsrb()
tr_idx, va_idx = track_split(ttr, ytr, 0.2, SEED)


def nchw(X):  # (N, H, W, C) -> (N, C, H, W), float32
    return np.ascontiguousarray(X.transpose(0, 3, 1, 2), dtype=np.float32)


Xtr, mean, std = to_float(Xtr_u8[tr_idx])
Xva, _, _ = to_float(Xtr_u8[va_idx], mean, std)
Xtr, Xva = nchw(Xtr), nchw(Xva)

hp = dict(arch="conv32-64-128,fc256", p_drop=0.4, reg=1e-4, lr=2e-3, batch=128,
          epochs=args.epochs, optimizer="adam", schedule="cosine",
          augment="shift3+brightness/contrast0.2", dtype="float32", split="track")
model = build_cnn(p_drop=hp["p_drop"], reg=hp["reg"], seed=SEED)
opt = Adam(model.params(), lr=hp["lr"])
t0 = time.time()
hist = train(model, opt, Xtr, ytr[tr_idx], Xva, ytr[va_idx], hp["epochs"], hp["batch"],
             SEED, scheduler=CosineLR(opt, hp["epochs"]), augment=augment,
             train_eval_n=5000, log_every=50)
train_time = time.time() - t0
print(f"mean epoch time (training only): {np.mean(hist['epoch_time']):.1f}s")

save_model(model, "checkpoints/b2_cnn.npz")
np.save("logs/b2_history.npy", hist)
plot_history(hist, "B2 NumPy CNN", "figures/b2_curves.png")

Xte, _, _ = to_float(Xte_u8, mean, std)
test_acc = accuracy(model, nchw(Xte), yte)
print(f"TEST accuracy: {test_acc:.4f}")
log_run("b2_cnn_numpy", "B2", hp, hp["epochs"], hist["train_acc"][-1], hist["val_acc"][-1],
        train_time, test_acc=test_acc,
        notes=f"mean epoch {np.mean(hist['epoch_time']):.1f}s")
