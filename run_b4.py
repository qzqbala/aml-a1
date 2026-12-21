"""B4: geometry of ReLU networks on make_moons.

1. Train ReLU MLPs: one hidden layer of width 8, 32, 128; two hidden layers of 16.
2. Count linear regions on a 400x400 grid by activation pattern, colour the plane.
3. Track the number of regions during training.
4. Take one region, build its affine map from the weights and the pattern,
   and check it against the network output.

python run_b4.py
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

from aml import SEED
from aml.trainer import log_run

os.makedirs("figures", exist_ok=True)
torch.manual_seed(SEED)
EPOCHS = 300
TRACK = [0, 1, 5, 20, 50, 100, 200, EPOCHS]   # epochs 0, 1, 5, 20 and the last (+ a few more)
ARCHS = {"1x8": [8], "1x32": [32], "1x128": [128], "2x16": [16, 16]}

X, y = make_moons(n_samples=1000, noise=0.2, random_state=SEED)
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(X))
tr, va = perm[:800], perm[800:]
Xt, yt = torch.tensor(X, dtype=torch.float64), torch.tensor(y)

# 400 x 400 grid over the data range
x0 = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 400)
x1 = np.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 400)
G = np.stack(np.meshgrid(x0, x1), -1).reshape(-1, 2)
Gt = torch.tensor(G, dtype=torch.float64)


def make_mlp(widths):
    layers, d = [], 2
    for w in widths:
        layers += [nn.Linear(d, w), nn.ReLU()]
        d = w
    layers.append(nn.Linear(d, 2))
    return nn.Sequential(*layers).double()


def patterns(model, pts):
    """Activation pattern of every point: concatenated 0/1 of all hidden ReLUs."""
    bits, h = [], pts
    with torch.no_grad():
        for layer in model:
            h = layer(h)
            if isinstance(layer, nn.ReLU):
                bits.append((h > 0).numpy())
    return np.concatenate(bits, axis=1)


def count_regions(model):
    """Number of distinct activation patterns on the grid, and a region id per point."""
    P = patterns(model, Gt)
    _, ids = np.unique(np.packbits(P, axis=1), axis=0, return_inverse=True)
    return ids.max() + 1, ids.ravel(), P


def affine_map(model, pattern):
    """f(x) = A x + c inside the region with this activation pattern.

    Each ReLU with a fixed pattern is a diagonal 0/1 matrix D, so the whole
    network is a product of affine maps: A = W_L D_{L-1} W_{L-1} ... D_1 W_1.
    """
    A, c, k = np.eye(2), np.zeros(2), 0
    for layer in model:
        if isinstance(layer, nn.Linear):
            W, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
            A, c = W @ A, W @ c + b
        elif isinstance(layer, nn.ReLU):
            d = pattern[k:k + A.shape[0]].astype(float)
            k += A.shape[0]
            A, c = d[:, None] * A, d * c
    return A, c


history, models = {}, {}
for name, widths in ARCHS.items():
    model = make_mlp(widths)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    counts, g = {}, torch.Generator().manual_seed(SEED)
    t0 = time.time()
    for ep in range(EPOCHS + 1):
        if ep in TRACK:
            counts[ep] = count_regions(model)[0]
        if ep == EPOCHS:
            break
        model.train()
        idx = torch.from_numpy(tr)[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(idx), 32):
            b = idx[i:i + 32]
            loss = loss_fn(model(Xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = lambda s: (model(Xt[s]).argmax(1) == yt[s]).double().mean().item()
        tr_acc, va_acc = acc(tr), acc(va)
    history[name], models[name] = counts, model
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name:6s} params {n_params:4d}  train {tr_acc:.3f}  val {va_acc:.3f}  "
          f"regions: " + ", ".join(f"ep{e}={n}" for e, n in counts.items()))
    log_run(f"b4_{name}", "B4", {"widths": widths, "lr": 0.01, "batch": 32}, EPOCHS,
            tr_acc, va_acc, time.time() - t0, notes=f"final regions={counts[EPOCHS]}")

# ---- 2. colour the plane by region ---------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, (name, model) in zip(axes, models.items()):
    n, ids, _ = count_regions(model)
    colours = np.random.default_rng(0).permutation(n)[ids]   # shuffle so neighbours differ
    ax.imshow(colours.reshape(400, 400), origin="lower", cmap="tab20", alpha=0.6,
              extent=(x0[0], x0[-1], x1[0], x1[-1]), aspect="auto")
    with torch.no_grad():
        dec = model(Gt).argmax(1).numpy().reshape(400, 400)
    ax.contour(x0, x1, dec, levels=[0.5], colors="k", linewidths=2)
    ax.scatter(X[:, 0], X[:, 1], c=y, s=4, cmap="bwr", edgecolors="none")
    ax.set(title=f"{name}: {n} linear regions", xlabel="x1", ylabel="x2")
fig.suptitle("Linear regions on a 400x400 grid (black line = decision boundary)")
fig.tight_layout()
fig.savefig("figures/b4_regions.png", dpi=120)

# ---- 3. regions during training -------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
for name, counts in history.items():
    ep = np.array(list(counts.keys()))
    ax.plot(np.maximum(ep, 0.5), list(counts.values()), "o-", label=name)
ax.set(xscale="log", xlabel="epoch (log scale; epoch 0 drawn at 0.5)",
       ylabel="number of linear regions on the grid",
       title="Linear regions during training")
ax.legend()
fig.tight_layout()
fig.savefig("figures/b4_regions_training.png", dpi=120)

# ---- 4. affine map of one region, checked against the network -------------------
model = models["2x16"]
n, ids, P = count_regions(model)
region = np.bincount(ids).argmax()                 # the largest region
pts = np.where(ids == region)[0]
A, c = affine_map(model, P[pts[0]])
with torch.no_grad():
    net_out = model(Gt[pts]).numpy()
aff_out = G[pts] @ A.T + c
print(f"\n2x16 network, largest region #{region}: {len(pts)} grid points")
print(f"affine map: logits = A x + c,  A =\n{np.round(A, 4)}\nc = {np.round(c, 4)}")
print(f"max |network - affine| over the region: {np.abs(net_out - aff_out).max():.2e}")
outside = np.where(ids != region)[0][:2000]
print(f"same map outside the region, max error: "
      f"{np.abs(model(Gt[outside]).detach().numpy() - (G[outside] @ A.T + c)).max():.2e}"
      " (should be large: each region has its own map)")
print("\nsaved figures/b4_regions.png, figures/b4_regions_training.png")
