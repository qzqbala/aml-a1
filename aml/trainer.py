"""Training loop and the experiment log (Part C: CSV written by code)."""
import csv
import json
import os
import time
from datetime import datetime

import numpy as np

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "logs", "experiments.csv")
FIELDS = ["date", "run", "task", "hyperparameters", "epochs",
          "train_acc", "val_acc", "test_acc", "time_s", "notes"]


def log_run(run, task, hparams, epochs, train_acc, val_acc, time_s,
            test_acc="", notes="", path=LOG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"date": datetime.now().isoformat(timespec="seconds"), "run": run,
                    "task": task, "hyperparameters": json.dumps(hparams), "epochs": epochs,
                    "train_acc": f"{train_acc:.4f}", "val_acc": f"{val_acc:.4f}",
                    "test_acc": test_acc if test_acc == "" else f"{test_acc:.4f}",
                    "time_s": f"{time_s:.1f}", "notes": notes})


def accuracy(model, X, y):
    return float((model.predict(X) == y).mean())


def train(model, optimizer, X, y, Xval, yval, epochs, batch_size, seed,
          scheduler=None, augment=None, verbose=True, train_eval_n=None, log_every=0):
    """Mini-batch training. Returns history dict for plotting."""
    rng = np.random.default_rng(seed)
    # accuracy on the full training set is slow for a CNN: use a fixed subset
    ev = np.arange(len(X)) if train_eval_n is None else \
        np.random.default_rng(seed + 1).choice(len(X), min(train_eval_n, len(X)), replace=False)
    hist = {"loss": [], "train_acc": [], "val_acc": [], "epoch_time": []}
    for epoch in range(epochs):
        if scheduler is not None:
            scheduler.step(epoch)
        t0 = time.time()
        model.train()
        order = rng.permutation(len(X))
        losses = []
        for i in range(0, len(X), batch_size):
            idx = order[i:i + batch_size]
            xb = X[idx] if augment is None else augment(X[idx], rng)
            losses.append(model.compute_loss_and_gradients(xb, y[idx]))
            optimizer.step()
            step = i // batch_size + 1
            if log_every and step % log_every == 0:
                print(f"  step {step}  loss {np.mean(losses[-log_every:]):.4f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
        hist["epoch_time"].append(time.time() - t0)
        hist["loss"].append(float(np.mean(losses)))
        hist["train_acc"].append(accuracy(model, X[ev], y[ev]))
        hist["val_acc"].append(accuracy(model, Xval, yval))
        if verbose:
            print(f"epoch {epoch + 1:3d}  loss {hist['loss'][-1]:.4f}  "
                  f"train {hist['train_acc'][-1]:.4f}  val {hist['val_acc'][-1]:.4f}  "
                  f"({hist['epoch_time'][-1]:.1f}s)")
    return hist
