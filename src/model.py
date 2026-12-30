"""Model creation, training components, and checkpoint loading."""

import timm
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import (
    BEST_PATH,
    LR,
    MIN_LR,
    MODEL_NAME,
    NUM_CLASSES,
    NUM_EPOCHS,
    WEIGHT_DECAY,
)


def build_model(
    model_name=MODEL_NAME,
    num_classes=NUM_CLASSES,
    pretrained=True,
    device=None,
):
    """Create a timm image classification model and move it to device."""
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    if device is not None:
        model = model.to(device)
    return model


def build_training_components(
    model,
    class_weights,
    device,
    use_amp,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    num_epochs=NUM_EPOCHS,
    min_lr=MIN_LR,
):
    """Create loss function, AdamW optimizer, cosine LR scheduler, and AMP scaler."""
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    return loss_fn, optimizer, scheduler, scaler


def load_best_model(
    best_path=BEST_PATH,
    model_name=MODEL_NAME,
    num_classes=NUM_CLASSES,
    device=None,
):
    """Load the best saved model weights and return the model in eval mode."""
    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    state_dict = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    if device is not None:
        model = model.to(device)
    return model.eval()
