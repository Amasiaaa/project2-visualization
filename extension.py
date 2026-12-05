"""Replay supplied linear-classifier states on a fixed Iris split and probe grid."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame


def _accuracy_axes(ax, last_epoch):
    ax.set_xlim(0, last_epoch)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Epoch (saved training state)")
    ax.set_ylabel("Accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(alpha=0.2)


def run_extension(output_dir):
    """Verify all saved states, then export snapshots, a curve and a replay GIF."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(__file__).resolve().parent / "data"
    with np.load(data_dir / "learning_states.npz", allow_pickle=False) as saved:
        weights, biases = saved["weights"], saved["biases"]
    history = np.genfromtxt(data_dir / "learning_history.csv", delimiter=",", names=True)
    epochs = np.arange(len(weights))
    if (weights.shape != (len(epochs), 2, 3)
            or biases.shape != (len(epochs), 3)
            or not np.array_equal(history["epoch"], epochs)
            or not np.isfinite(weights).all() or not np.isfinite(biases).all()):
        raise ValueError("Saved state shapes, values or history epochs are inconsistent.")

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])
    standardized = scaler.transform(X)

    # Recompute every epoch from W/b instead of trusting the CSV or refitting.
    scores = np.einsum("nd,edc->enc", standardized, weights) + biases[:, None, :]
    predictions = scores.argmax(axis=2)
    train_accuracy = (predictions[:, train] == y[train]).mean(axis=1)
    val_accuracy = (predictions[:, val] == y[val]).mean(axis=1)
    errors = {
        "train": float(np.max(np.abs(train_accuracy - history["train_accuracy"]))),
        "validation": float(np.max(np.abs(val_accuracy - history["val_accuracy"]))),
    }
    if max(errors.values()) > 1e-12:
        raise ValueError(f"Saved states disagree with supplied accuracy history: {errors}")
    print(f"VERIFIED {len(epochs)} saved states; accuracy/history errors: {errors}", flush=True)

    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = {
        "xx": xx, "yy": yy,
        "standardized": scaler.transform(np.column_stack([xx.ravel(), yy.ravel()])),
    }
    best_epoch = int(np.argmax(val_accuracy))
    checkpoints = (0, 15, best_epoch, int(epochs[-1]))

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for ax, epoch in zip(axes.ravel(), checkpoints):
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, xx.shape, X, y)
        ax.set_title(
            f"Epoch {epoch} | train {train_accuracy[epoch]:.1%} | "
            f"validation {val_accuracy[epoch]:.1%}", fontsize=11,
        )
    fig.suptitle("Saved-state replay: fixed flowers, changing decision regions", fontsize=14)
    fig.savefig(output_dir / "learning_snapshots.png", dpi=160)
    plt.close(fig)
    print("SAVED learning_snapshots", flush=True)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(epochs, train_accuracy, color="#2563eb", label="Training (105 flowers)")
    ax.plot(epochs, val_accuracy, "--", color="#d97706", label="Validation (45 flowers)")
    _accuracy_axes(ax, int(epochs[-1]))
    ax.set_title("Accuracy across saved states | fixed training/validation split")
    ax.legend(loc="upper left")
    ax.scatter([best_epoch, epochs[-1]], val_accuracy[[best_epoch, -1]], c="#d97706", zorder=3)
    ax.annotate(
        f"First highest validation: epoch {best_epoch}\n"
        f"{val_accuracy[best_epoch]:.1%} ({int(round(val_accuracy[best_epoch] * len(val)))}/45)",
        xy=(best_epoch, val_accuracy[best_epoch]), xytext=(0.48, 0.48),
        textcoords="axes fraction", fontsize=10,
        arrowprops={"arrowstyle": "->", "color": "#64748b"},
    )
    ax.annotate(
        f"Final state: epoch {epochs[-1]}\n"
        f"{val_accuracy[-1]:.1%} ({int(round(val_accuracy[-1] * len(val)))}/45)",
        xy=(epochs[-1], val_accuracy[-1]), xytext=(0.68, 0.20),
        textcoords="axes fraction", fontsize=10,
        arrowprops={"arrowstyle": "->", "color": "#64748b"},
    )
    fig.savefig(output_dir / "learning_accuracy.png", dpi=160)
    plt.close(fig)
    print("SAVED learning_accuracy", flush=True)

    # Sample every fifth saved state for a readable, compact replay; include the end.
    frame_epochs = sorted(set(range(0, len(epochs), 5)) | {int(epochs[-1])})
    fig, (map_ax, curve_ax) = plt.subplots(
        1, 2, figsize=(11, 4.8), layout="constrained",
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    train_line, = curve_ax.plot([], [], color="#2563eb", label="Training (105)")
    val_line, = curve_ax.plot([], [], "--", color="#d97706", label="Validation (45)")
    train_marker, = curve_ax.plot([], [], "o", color="#2563eb", markersize=4, zorder=3)
    val_marker, = curve_ax.plot([], [], "s", color="#d97706", markersize=4, zorder=3)
    cursor = curve_ax.axvline(0, color="#64748b", linewidth=1, alpha=0.6)
    _accuracy_axes(curve_ax, int(epochs[-1]))
    curve_ax.set_title("Accuracy up to the current epoch", fontsize=11)
    curve_ax.legend(loc="lower right", fontsize=9)
    title = fig.suptitle("Saved-state replay", fontsize=13)

    def update(epoch):
        map_ax.clear()
        draw_frame(map_ax, (weights[epoch], biases[epoch]), grid, xx.shape, X, y)
        map_ax.set_title("Fixed flowers and probe coordinates", fontsize=11)
        train_line.set_data(epochs[:epoch + 1], train_accuracy[:epoch + 1])
        val_line.set_data(epochs[:epoch + 1], val_accuracy[:epoch + 1])
        train_marker.set_data([epoch], [train_accuracy[epoch]])
        val_marker.set_data([epoch], [val_accuracy[epoch]])
        cursor.set_xdata([epoch, epoch])
        title.set_text(
            f"Saved-state replay | epoch {epoch}/{epochs[-1]} | "
            f"train {train_accuracy[epoch]:.1%} | validation {val_accuracy[epoch]:.1%}"
        )

    animation = FuncAnimation(
        fig, update, frames=frame_epochs, interval=1000 / 6,
        repeat=True, blit=False, cache_frame_data=False,
    )
    try:
        animation.save(output_dir / "learning_replay.gif", writer=PillowWriter(fps=6), dpi=95)
    finally:
        plt.close(fig)
    print(f"SAVED learning_replay ({len(frame_epochs)} frames)", flush=True)

    metrics = {
        "state_count": len(epochs), "train_count": len(train), "validation_count": len(val),
        "history_max_absolute_error": errors,
        "first_highest_validation_epoch": best_epoch,
        "animation_epochs": frame_epochs,
        "checkpoints": [
            {"epoch": epoch, "train_accuracy": float(train_accuracy[epoch]),
             "validation_accuracy": float(val_accuracy[epoch]),
             "train_correct": int(np.sum(predictions[epoch, train] == y[train])),
             "validation_correct": int(np.sum(predictions[epoch, val] == y[val]))}
            for epoch in checkpoints
        ],
    }
    (output_dir / "learning_replay_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print("SAVED learning_replay_metrics.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    run_extension(parser.parse_args().out)
