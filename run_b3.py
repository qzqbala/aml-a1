"""B3.2: best PyTorch model from scratch on GTSRB (target: >= 98.85% test).

Every run is appended to logs/experiments.csv (the experiment table).
Choose settings on the track-split validation; then, for the final model,
retrain on all training data with --full and evaluate on test once.

Examples:
  python run_b3.py --change "baseline" --epochs 15
  python run_b3.py --change "+label smoothing" --label-smoothing 0.1
  python run_b3.py --change "final, all train data" --full --test
"""
import argparse
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aml import SEED
from aml.data import load_gtsrb, track_split, to_float
from aml.trainer import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--change", default="baseline", help="what changed vs previous run")
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--wd", type=float, default=5e-4)
ap.add_argument("--width", type=int, default=32, help="channels of the first block")
ap.add_argument("--dropout", type=float, default=0.3)
ap.add_argument("--label-smoothing", type=float, default=0.0)
ap.add_argument("--no-augment", action="store_true")
ap.add_argument("--weighted", action="store_true", help="class-weighted loss (B3.3)")
ap.add_argument("--full", action="store_true", help="train on all training data")
ap.add_argument("--test", action="store_true", help="evaluate on the test set")
ap.add_argument("--name", default=None, help="checkpoint name")
args = ap.parse_args()

torch.manual_seed(SEED)
np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", dev)
os.makedirs("checkpoints", exist_ok=True)

# ---- data --------------------------------------------------------------------
Xtr_u8, ytr, ttr, Xte_u8, yte = load_gtsrb()
tr_idx, va_idx = track_split(ttr, ytr, 0.2, SEED)
if args.full:
    tr_idx = np.arange(len(ytr))
Xtr, mean, std = to_float(Xtr_u8[tr_idx])
Xva, _, _ = to_float(Xtr_u8[va_idx], mean, std)
t = lambda X: torch.from_numpy(np.ascontiguousarray(X.transpose(0, 3, 1, 2)))
Xtr, Xva = t(Xtr), t(Xva)
y_tr, y_va = torch.from_numpy(ytr[tr_idx]), torch.from_numpy(ytr[va_idx])


def augment(x):
    """Per-sample random rotation +-12 deg, scale 0.9-1.1, shift +-10%,
    brightness/contrast. One affine_grid call for the whole batch."""
    n = x.shape[0]
    ang = (torch.rand(n) * 2 - 1) * math.radians(12)
    sc = 1 + (torch.rand(n) * 2 - 1) * 0.1
    tx, ty = [(torch.rand(n) * 2 - 1) * 0.2 for _ in range(2)]  # 0.2 = 10% of [-1, 1]
    theta = torch.stack([
        torch.stack([torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
        torch.stack([torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1).to(x)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    c = (1 + (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * 0.3)
    b = (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * 0.3
    return x * c + b


# ---- model -------------------------------------------------------------------
def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class Net(nn.Module):
    def __init__(self, w, p):
        super().__init__()
        self.features = nn.Sequential(block(3, w), block(w, 2 * w), block(2 * w, 4 * w))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(4 * w * 16, 256),
                                  nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(p),
                                  nn.Linear(256, 43))

    def forward(self, x):
        return self.head(self.features(x))


model = Net(args.width, args.dropout).to(dev)
weights = None
if args.weighted:  # inverse class frequency, normalised to mean 1
    counts = torch.bincount(y_tr, minlength=43).float()
    weights = (counts.sum() / (43 * counts)).to(dev)
crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
steps = args.epochs * math.ceil(len(y_tr) / args.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)


@torch.no_grad()
def predict(X, bs=1024):
    model.eval()
    return torch.cat([model(X[i:i + bs].to(dev)).argmax(1).cpu() for i in range(0, len(X), bs)])


# ---- train -------------------------------------------------------------------
g = torch.Generator().manual_seed(SEED)
t0 = time.time()
for ep in range(args.epochs):
    model.train()
    te = time.time()
    perm = torch.randperm(len(y_tr), generator=g)
    tot = 0.0
    for i in range(0, len(perm), args.batch):
        idx = perm[i:i + args.batch]
        xb, yb = Xtr[idx].to(dev), y_tr[idx].to(dev)
        if not args.no_augment:
            xb = augment(xb)
        loss = crit(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item() * len(idx)
    val_acc = (predict(Xva) == y_va).float().mean().item()
    print(f"epoch {ep + 1:3d}  loss {tot / len(y_tr):.4f}  val {val_acc:.4f}"
          f"{'  (val is inside train: --full)' if args.full else ''}  ({time.time() - te:.0f}s)",
          flush=True)
train_time = time.time() - t0

name = args.name or ("b3_final" if args.full else "b3_last")
torch.save({"model": model.state_dict(), "args": vars(args), "mean": mean, "std": std},
           f"checkpoints/{name}.pt")

test_acc = ""
if args.test:
    Xte, _, _ = to_float(Xte_u8, mean, std)
    test_acc = (predict(t(Xte)) == torch.from_numpy(yte)).float().mean().item()
    print(f"TEST accuracy: {test_acc:.4f}")

hp = {k: v for k, v in vars(args).items() if k not in ("change", "test", "name")}
log_run(f"b3_{name}", "B3", hp, args.epochs, float("nan"), val_acc, train_time,
        test_acc=test_acc, notes=args.change)
print(f"total time {train_time / 60:.1f} min")
