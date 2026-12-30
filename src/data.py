"""Dataset wrapper, Albumentations transforms, stratified splits, and DataLoaders."""

import io

import albumentations as albu
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from datasets import load_dataset
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .config import (
    BATCH_SIZE,
    DATASET_NAME,
    IMAGE_COL,
    IMG_SIZE,
    LABEL_COL,
    MEAN,
    SEED,
    STD,
    TEST_SIZE,
    VAL_SIZE,
)


class CustomDataset(Dataset):
    """Wraps one split of a Hugging Face image dataset."""

    def __init__(
        self,
        hf_data,
        transforms=None,
        return_label=True,
        image_col=IMAGE_COL,
        label_col=LABEL_COL,
    ):
        self.data = hf_data
        self.transforms = transforms
        self.return_label = return_label
        self.image_col = image_col
        self.label_col = label_col

    def __len__(self):
        return len(self.data)

    @staticmethod
    def _to_pil(img):
        if isinstance(img, Image.Image):
            return img
        if isinstance(img, dict) and img.get("bytes") is not None:
            return Image.open(io.BytesIO(img["bytes"]))
        raise ValueError(f"Unknown image format: {type(img)}")

    def __getitem__(self, idx):
        item = self.data[idx]
        image = np.array(self._to_pil(item[self.image_col]).convert("RGB"))
        if self.transforms:
            image = self.transforms(image=image)["image"]
        if self.return_label:
            return image, int(item[self.label_col])
        return image


def get_transforms(img_size=IMG_SIZE, mean=MEAN, std=STD):
    """Build (train_transform, val_transform) pipelines."""
    train_transform = albu.Compose([
        albu.HorizontalFlip(p=0.5),
        albu.Resize(img_size, img_size),
        albu.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    val_transform = albu.Compose([
        albu.Resize(img_size, img_size),
        albu.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    return train_transform, val_transform


def load_and_split_data(
    dataset_name=DATASET_NAME,
    image_col=IMAGE_COL,
    label_col=LABEL_COL,
    val_size=VAL_SIZE,
    test_size=TEST_SIZE,
    batch_size=BATCH_SIZE,
    img_size=IMG_SIZE,
    num_workers=0,
    seed=SEED,
):
    """Load the dataset, perform stratified train/val/test splits, and build DataLoaders.

    Reads labels directly from the label column to avoid decoding images during splitting.
    """
    dataset = load_dataset(dataset_name, verification_mode="no_checks")
    full = dataset["train"]
    labels = np.array(full[label_col])
    all_idx = np.arange(len(full))

    # Step 1: hold out the test set
    trainval_idx, test_idx = train_test_split(
        all_idx, test_size=test_size, random_state=seed, stratify=labels
    )

    # Step 2: split remaining data into train and validation
    val_fraction = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=val_fraction,
        random_state=seed,
        stratify=labels[trainval_idx],
    )

    # Verify splits do not overlap
    assert not (set(train_idx) & set(val_idx))
    assert not (set(train_idx) & set(test_idx))
    assert not (set(val_idx) & set(test_idx))

    train_split = full.select(train_idx.tolist())
    val_split = full.select(val_idx.tolist())
    test_split = full.select(test_idx.tolist())

    train_transform, val_transform = get_transforms(img_size=img_size)
    train_dataset = CustomDataset(train_split, train_transform, True, image_col, label_col)
    val_dataset = CustomDataset(val_split, val_transform, True, image_col, label_col)
    test_dataset = CustomDataset(test_split, val_transform, True, image_col, label_col)

    loader_args = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_args)

    # Compute balanced class weights from the training split only
    counts = np.bincount(labels[train_idx])
    class_weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float)

    print("Train / Val / Test:", len(train_dataset), len(val_dataset), len(test_dataset))
    print("Train balance [AI, Real]:", np.bincount(labels[train_idx]))
    print("Val balance   [AI, Real]:", np.bincount(labels[val_idx]))
    print("Test balance  [AI, Real]:", np.bincount(labels[test_idx]))
    print("Class weights [AI, Real]:", class_weights)

    return {
        "full": full,
        "labels": labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "train_split": train_split,
        "val_split": val_split,
        "test_split": test_split,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_weights": class_weights,
    }
