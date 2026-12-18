"""Training curves."""
import matplotlib.pyplot as plt


def plot_history(hist, title, path=None):
    ep = range(1, len(hist["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(ep, hist["loss"], label="train loss")
    ax1.set(title=f"{title}: loss", xlabel="epoch", ylabel="cross-entropy")
    ax1.legend()
    ax2.plot(ep, hist["train_acc"], label="train")
    ax2.plot(ep, hist["val_acc"], label="validation (track split)")
    ax2.set(title=f"{title}: accuracy", xlabel="epoch", ylabel="accuracy")
    ax2.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig
