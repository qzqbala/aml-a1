"""B3.3: class imbalance analysis on the test set.

Compares the final model (plain loss) with the same model trained with a
class-weighted loss: accuracy, balanced accuracy, recall of the 5 rarest and
the 5 weakest classes. Plots the confusion matrix and 10 test images for each
of the two most frequent confusions.

Needs checkpoints/b3_final.pt and checkpoints/b3_weighted.pt:
  python run_b3.py --change "final: class-weighted loss" --label-smoothing 0.1 \
      --width 48 --epochs 40 --full --test --weighted --name b3_weighted
  python analyze_b3.py
"""
import csv
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from scipy.stats import spearmanr

from aml.data import load_gtsrb, to_float
from aml.torch_models import Net, predict_logits, GTSRB_CLASSES as NAMES

dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("figures", exist_ok=True)
Xtr_u8, ytr, ttr, Xte_u8, yte = load_gtsrb()
counts = np.bincount(ytr, minlength=43)


def evaluate(name):
    ck = torch.load(f"checkpoints/{name}.pt", map_location=dev, weights_only=False)
    a = ck["args"]
    model = Net(a["width"], a["dropout"]).to(dev)
    model.load_state_dict(ck["model"])
    Xte, _, _ = to_float(Xte_u8, ck["mean"], ck["std"])
    X = torch.from_numpy(np.ascontiguousarray(Xte.transpose(0, 3, 1, 2)))
    pred = predict_logits(model, X, dev).argmax(1).numpy()
    cm = confusion_matrix(yte, pred, labels=range(43))
    recall = cm.diagonal() / cm.sum(axis=1)
    return pred, cm, recall


runs = {"plain loss": evaluate("b3_final"), "class-weighted loss": evaluate("b3_weighted")}
rarest = np.argsort(counts)[:5]
weakest = np.argsort(runs["plain loss"][2])[:5]   # weakest classes of the plain model

print(f"class sizes in train: min {counts.min()} ({NAMES[counts.argmin()]}), "
      f"max {counts.max()} ({NAMES[counts.argmax()]}), ratio {counts.max() / counts.min():.1f}x\n")
print(f"{'':22s}{'accuracy':>10s}{'balanced':>10s}{'5 rarest':>10s}{'5 weakest':>10s}")
for name, (pred, cm, rec) in runs.items():
    print(f"{name:22s}{(pred == yte).mean():10.4f}{balanced_accuracy_score(yte, pred):10.4f}"
          f"{rec[rarest].mean():10.4f}{rec[weakest].mean():10.4f}")

for title, cls in [("5 rarest classes", rarest), ("5 weakest classes (plain model)", weakest)]:
    print(f"\n{title}:")
    for c in cls:
        print(f"  {c:2d} {NAMES[c]:32s} train n={counts[c]:4d}  "
              + "  ".join(f"{n}: {r[2][c]:.4f}" for n, r in runs.items()))

overlap = set(rarest) & set(weakest)
rho, p = spearmanr(counts, runs["plain loss"][2])
print(f"\nrarest & weakest overlap: {sorted(overlap) or 'none'}")
print(f"Spearman correlation(class size, recall) = {rho:.3f} (p = {p:.3f})")

# per-class table for the report
with open("logs/b3_per_class.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class", "name", "train_count", "test_count", "recall_plain", "recall_weighted"])
    for c in range(43):
        w.writerow([c, NAMES[c], counts[c], (yte == c).sum(),
                    f"{runs['plain loss'][2][c]:.4f}", f"{runs['class-weighted loss'][2][c]:.4f}"])

# confusion matrix of the plain model (diagonal hidden so errors are visible)
pred, cm, _ = runs["plain loss"]
off = cm.copy()
np.fill_diagonal(off, 0)
fig, ax = plt.subplots(figsize=(11, 10))
im = ax.imshow(off, cmap="Reds")
ax.set(title="Confusion matrix, test set (diagonal hidden; colour = number of errors)",
       xlabel="predicted class", ylabel="true class", xticks=range(43), yticks=range(43))
ax.tick_params(labelsize=6)
fig.colorbar(im, ax=ax, label="errors")
fig.tight_layout()
fig.savefig("figures/b3_confusion.png", dpi=130)

# two most frequent confusions, 10 images each
flat = np.argsort(off.ravel())[::-1][:2]
fig, axes = plt.subplots(2, 10, figsize=(16, 4))
for row, k in enumerate(flat):
    t, pr = divmod(k, 43)
    idx = np.where((yte == t) & (pred == pr))[0][:10]
    print(f"confusion #{row + 1}: true {t} ({NAMES[t]}) -> predicted {pr} ({NAMES[pr]}): "
          f"{off[t, pr]} times")
    for j in range(10):
        ax = axes[row, j]
        ax.axis("off")
        if j < len(idx):
            ax.imshow(Xte_u8[idx[j]])
    axes[row, 0].set_title(f"true: {NAMES[t]}\npredicted: {NAMES[pr]}", fontsize=8, loc="left")
fig.suptitle("Two most frequent confusions (test images, 32x32)")
fig.tight_layout()
fig.savefig("figures/b3_top_confusions.png", dpi=130)
print("\nsaved figures/b3_confusion.png, figures/b3_top_confusions.png, logs/b3_per_class.csv")
