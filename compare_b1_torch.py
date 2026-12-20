"""B3.1: the B1 network rebuilt in PyTorch with our NumPy weights.
Outputs, loss and all gradients must agree to 1e-6 on the same batch
(float64, training-mode BatchNorm, the same dropout mask).

python compare_b1_torch.py
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aml import SEED, H
from aml.data import load_gtsrb, track_split, to_float
from aml.layers import Dropout
from aml.model import build_b1_model
from aml.io import load_model

REG = 1e-4

# ---- NumPy side ------------------------------------------------------------
Xtr_u8, ytr, ttr, _, _ = load_gtsrb()
tr_idx, _ = track_split(ttr, ytr, 0.2, SEED)
Xall, _, _ = to_float(Xtr_u8[tr_idx])
batch = np.random.default_rng(SEED).choice(len(tr_idx), 64, replace=False)
X = Xall[batch].reshape(64, -1).astype(np.float64)
y = ytr[tr_idx][batch]

np_model = build_b1_model(3072, H, p_drop=0.3, reg=REG, seed=SEED)   # float64
if os.path.exists("checkpoints/b1_mlp.npz"):
    load_model(np_model, "checkpoints/b1_mlp.npz")
    print("using trained B1 weights")
drop = next(l for l in np_model.layers if isinstance(l, Dropout))
drop.fixed_mask = True

np_model.train()
np_loss = np_model.compute_loss_and_gradients(X, y)   # draws the dropout mask
np_logits = np_model.forward(X)                       # same mask, same batch stats
mask = drop.mask
P = np_model.params()


# ---- PyTorch side ----------------------------------------------------------
class TorchB1(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc0, self.bn1 = nn.Linear(3072, H), nn.BatchNorm1d(H, eps=1e-5, momentum=0.1)
        self.fc4, self.bn5 = nn.Linear(H, H), nn.BatchNorm1d(H, eps=1e-5, momentum=0.1)
        self.fc7 = nn.Linear(H, 43)

    def forward(self, x, mask):
        h = F.relu(self.bn1(self.fc0(x)))
        h = h * mask                       # our inverted-dropout mask, already scaled
        h = F.relu(self.bn5(self.fc4(h)))
        return self.fc7(h)


tm = TorchB1().double().train()
with torch.no_grad():
    for i, fc in [(0, tm.fc0), (4, tm.fc4), (7, tm.fc7)]:
        fc.weight.copy_(torch.from_numpy(P[f"{i}.FullyConnected.W"].value.T))  # torch: (out, in)
        fc.bias.copy_(torch.from_numpy(P[f"{i}.FullyConnected.B"].value[0]))
    for i, bn in [(1, tm.bn1), (5, tm.bn5)]:
        bn.weight.copy_(torch.from_numpy(P[f"{i}.BatchNorm1d.gamma"].value[0]))
        bn.bias.copy_(torch.from_numpy(P[f"{i}.BatchNorm1d.beta"].value[0]))

logits = tm(torch.from_numpy(X), torch.from_numpy(mask))
loss = F.cross_entropy(logits, torch.from_numpy(y)) + REG * sum(
    (fc.weight ** 2).sum() for fc in [tm.fc0, tm.fc4, tm.fc7])
loss.backward()

# ---- compare ---------------------------------------------------------------
pairs = {
    "logits": (np_logits, logits.detach().numpy()),
    "loss": (np.array(np_loss), loss.detach().numpy()),
}
for i, fc in [(0, tm.fc0), (4, tm.fc4), (7, tm.fc7)]:
    pairs[f"fc{i}.W grad"] = (P[f"{i}.FullyConnected.W"].grad, fc.weight.grad.numpy().T)
    pairs[f"fc{i}.b grad"] = (P[f"{i}.FullyConnected.B"].grad[0], fc.bias.grad.numpy())
for i, bn in [(1, tm.bn1), (5, tm.bn5)]:
    pairs[f"bn{i}.gamma grad"] = (P[f"{i}.BatchNorm1d.gamma"].grad[0], bn.weight.grad.numpy())
    pairs[f"bn{i}.beta grad"] = (P[f"{i}.BatchNorm1d.beta"].grad[0], bn.bias.grad.numpy())

ok = True
for name, (a, b) in pairs.items():
    err = np.abs(a - b).max()
    ok &= err < 1e-6
    print(f"{name:18s} max abs diff = {err:.2e}  {'OK' if err < 1e-6 else 'FAIL'}")
print("\nNumPy and PyTorch agree to 1e-6" if ok else "\nMISMATCH")
