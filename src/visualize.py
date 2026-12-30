"""Visualization and sample-image export helpers."""

import os
import random

import matplotlib.pyplot as plt
import numpy as np

from .config import (
    CURVES_PATH,
    IMAGE_COL,
    LABEL_COL,
    LABEL_MAP,
    OUTPUT_DIR,
    SAVE_PER_CLASS,
    SEED,
)


def show_random_samples(
    split,
    label_col=LABEL_COL,
    image_col=IMAGE_COL,
    label_map=LABEL_MAP,
    rows=3,
    cols=5,
    seed=SEED,
    save_path=None,
    show=True,
):
    """Display (and optionally save) a grid of random samples from a dataset split."""
    rng = random.Random(seed)
    indices = rng.sample(range(len(split)), rows * cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))

    for ax, idx in zip(axes.flat, indices):
        item = split[idx]
        label = item[label_col]
        ax.imshow(item[image_col])
        ax.set_title(f"{label_map[label]} ({label})", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved sample grid to '{save_path}'")
    if show:
        plt.show()
    else:
        plt.close(fig)


def save_test_samples(
    test_split,
    test_idx,
    labels,
    output_dir=OUTPUT_DIR,
    save_per_class=SAVE_PER_CLASS,
    label_map=LABEL_MAP,
    image_col=IMAGE_COL,
    seed=SEED,
):
    """Save held-out test images per class for quick single-image inference testing."""
    folders = {
        0: os.path.join(output_dir, "AI"),
        1: os.path.join(output_dir, "Real"),
    }
    for folder in folders.values():
        os.makedirs(folder, exist_ok=True)

    test_labels = labels[test_idx]
    rng = random.Random(seed)
    n_save = min(save_per_class, *[int((test_labels == c).sum()) for c in (0, 1)])

    for cls, folder in folders.items():
        positions = np.where(test_labels == cls)[0].tolist()
        for n, pos in enumerate(rng.sample(positions, n_save)):
            original_idx = int(test_idx[pos])
            prefix = label_map[cls].split("-")[0].lower()
            img = test_split[pos][image_col]
            img.save(os.path.join(folder, f"{prefix}_{n:03d}_idx_{original_idx}.png"))

    print(f"Saved {n_save} images per class in '{output_dir}'")


def plot_history(history, save_path=CURVES_PATH, show=True):
    """Plot training/validation loss, accuracy & macro F1, and learning rate curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train loss")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Val loss")
    axes[0].set_title("Loss")

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train acc")
    axes[1].plot(epochs, history["val_acc"], marker="o", label="Val acc")
    axes[1].plot(epochs, history["val_f1"], marker="o", label="Val F1 (macro)")
    axes[1].set_title("Accuracy and F1")

    axes[2].plot(epochs, history["lr"], marker="o", color="purple", label="Learning rate")
    axes[2].set_title("Learning rate")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved training curves to '{save_path}'")
    if show:
        plt.show()
    else:
        plt.close(fig)
