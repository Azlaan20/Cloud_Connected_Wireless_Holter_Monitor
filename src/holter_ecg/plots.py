"""Figures for the README and the notebook."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiment import Run


def save_figures(run: Run, folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    test = run.results["neural_network"]["test"]
    table = np.array(
        [[test["true_abnormal"], test["missed_abnormal"]], [test["false_alarm"], test["true_normal"]]], dtype=int
    )
    share = table / table.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(5.2, 4.2))
    axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(table):
        colour = "white" if share[row, column] > 0.5 else "black"
        axis.text(
            column, row, f"{count}\n{share[row, column]:.1%}", ha="center", va="center", color=colour, fontsize=13
        )
    axis.set_xticks([0, 1], ["abnormal", "normal"])
    axis.set_yticks([0, 1], ["abnormal", "normal"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Strict test, neural network")
    figure.tight_layout()
    figure.savefig(folder / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.2, 3.8))
    epochs = np.arange(1, len(run.history["loss"]) + 1)
    axis.plot(epochs, run.history["loss"], label="training", color="#1f5fa8")
    axis.plot(epochs, run.history["val_loss"], label="validation", color="#d1701f")
    best = int(np.argmin(run.history["val_loss"])) + 1
    axis.axvline(best, color="grey", linestyle=":", linewidth=1.2, label=f"weights kept (epoch {best})")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_ylim(bottom=0)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(folder / "learning_curve.png", dpi=180)
    plt.close(figure)
