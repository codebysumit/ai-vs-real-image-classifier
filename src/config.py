"""Central configuration, reproducibility, and device settings."""

import os
import random

import numpy as np
import torch

# ---------- Data ----------
DATASET_NAME = "Parveshiiii/AI-vs-Real"
IMAGE_COL = "image"
LABEL_COL = "binary_label"
LABEL_MAP = {0: "AI-generated", 1: "Real"}
VAL_SIZE = 0.15   # share of the full dataset
TEST_SIZE = 0.15  # share of the full dataset

# ---------- Image preprocessing ----------
IMG_SIZE = 384
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# ---------- Model and training ----------
MODEL_NAME = "tf_efficientnetv2_s.in21k_ft_in1k"
NUM_CLASSES = 2
BATCH_SIZE = 16
NUM_EPOCHS = 10
LR = 1e-4
WEIGHT_DECAY = 1e-2
MIN_LR = 1e-6
PATIENCE = 3      # stop if val macro F1 does not improve for this many epochs
GRAD_CLIP = 1.0
SEED = 42

# ---------- Checkpoints and outputs ----------
RESUME = True
SAVE_PER_CLASS = 20

CKPT_DIR = "checkpoints"
BEST_PATH = os.path.join(CKPT_DIR, "best_model.pth")
LAST_PATH = os.path.join(CKPT_DIR, "last_checkpoint.pth")
OUTPUT_DIR = "saved_images"
PREDICTIONS_CSV = "test_predictions.csv"
CURVES_PATH = "training_curves.png"


def set_seed(seed=SEED):
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Return (device, use_amp, num_workers) for the current machine."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    num_workers = min(2, os.cpu_count() or 0)
    return device, use_amp, num_workers
