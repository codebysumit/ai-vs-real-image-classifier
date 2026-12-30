"""Training loop with mixed precision, gradient clipping, early stopping, and resume."""

import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm.auto import tqdm

from .config import BEST_PATH, GRAD_CLIP, LAST_PATH, NUM_EPOCHS, PATIENCE, RESUME


def evaluate(model, loader, loss_fn, device, use_amp):
    """Run one evaluation pass and return (avg_loss, accuracy, macro_f1)."""
    model.eval()
    total_loss, all_labels, all_preds = 0.0, [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = loss_fn(out, y)
            total_loss += loss.item()
            all_labels.extend(y.cpu().numpy())
            all_preds.extend(out.argmax(dim=1).cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    acc = float((all_labels == all_preds).mean())
    f1 = float(f1_score(all_labels, all_preds, average="macro"))
    return total_loss / len(loader), acc, f1


def train_one_epoch(
    model,
    loader,
    optimizer,
    loss_fn,
    scaler,
    device,
    use_amp,
    epoch,
    num_epochs,
    grad_clip=GRAD_CLIP,
):
    """Train the model for one epoch and return (avg_loss, accuracy)."""
    model.train()
    run_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
    for images, labels_ in pbar:
        images = images.to(device, non_blocking=True)
        labels_ = labels_.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = loss_fn(outputs, labels_)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        run_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels_).sum().item()
        total += labels_.size(0)
        pbar.set_postfix(
            loss=f"{run_loss / (pbar.n + 1):.4f}",
            acc=f"{correct / total:.4f}",
        )

    return run_loss / len(loader), correct / total


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    loss_fn,
    scaler,
    device,
    use_amp,
    num_epochs=NUM_EPOCHS,
    patience=PATIENCE,
    grad_clip=GRAD_CLIP,
    resume=RESUME,
    best_path=BEST_PATH,
    last_path=LAST_PATH,
):
    """Train the model across epochs, saving best weights (by macro F1) and resume state."""
    for path in (best_path, last_path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "lr": [],
    }
    start_epoch, best_f1, bad_epochs = 0, 0.0, 0

    if resume and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        history = ckpt["history"]
        best_f1 = ckpt["best_f1"]
        bad_epochs = ckpt["bad_epochs"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}. Best F1 so far: {best_f1:.4f}")

    for epoch in range(start_epoch, num_epochs):
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            scaler,
            device,
            use_amp,
            epoch,
            num_epochs,
            grad_clip=grad_clip,
        )
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, loss_fn, device, use_amp)
        scheduler.step()

        for key, value in zip(
            history, [train_loss, train_acc, val_loss, val_acc, val_f1, lr_now]
        ):
            history[key].append(value)

        print(
            f"LR {lr_now:.2e} | Train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"Val loss {val_loss:.4f} acc {val_acc:.4f} F1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            torch.save(model.state_dict(), best_path)
            print(f"  New best model saved (F1 {best_f1:.4f})")
        else:
            bad_epochs += 1

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "history": history,
                "best_f1": best_f1,
                "bad_epochs": bad_epochs,
            },
            last_path,
        )

        if bad_epochs >= patience:
            print(f"Early stop: no improvement for {patience} epochs.")
            break

    print(f"\nTraining complete. Best val F1: {best_f1:.4f}")
    return history
