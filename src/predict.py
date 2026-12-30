"""Single-image inference utilities."""

import glob
import os
import random

import numpy as np
import torch
from PIL import Image

from .config import IMG_SIZE, LABEL_MAP, OUTPUT_DIR
from .data import get_transforms


def pick_sample_image(output_dir=OUTPUT_DIR):
    """Pick a random PNG image saved under output_dir/AI or output_dir/Real."""
    ai_images = sorted(glob.glob(os.path.join(output_dir, "AI", "*.png")))
    real_images = sorted(glob.glob(os.path.join(output_dir, "Real", "*.png")))
    images = ai_images + real_images
    if not images:
        raise FileNotFoundError(
            f"No saved images found in '{output_dir}'. "
            "Run with --mode save-samples first, or pass --image <path>."
        )
    return random.choice(images)


def predict_image(
    image_path,
    model,
    device,
    use_amp,
    img_size=IMG_SIZE,
    label_map=LABEL_MAP,
):
    """Predict whether a single image is AI-generated or Real.

    Returns (pred_index, confidence, probabilities_array).
    """
    _, val_transform = get_transforms(img_size=img_size)
    image_np = np.array(Image.open(image_path).convert("RGB"))
    tensor = val_transform(image=image_np)["image"].unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=use_amp):
        out = model(tensor)
    probs = torch.softmax(out.float(), dim=1)[0]
    pred = int(probs.argmax())
    conf = float(probs[pred])
    probs_np = probs.cpu().numpy()

    print(f"Image: {image_path}")
    print(f"Prediction: {label_map[pred]} ({pred})")
    print(f"Confidence: {conf:.2%}")
    print(
        f"All scores: {label_map[0]} {probs_np[0]:.2%} | {label_map[1]} {probs_np[1]:.2%}"
    )
    return pred, conf, probs_np
