"""Final evaluation on the held-out test set."""

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm.auto import tqdm

from .config import LABEL_MAP, PREDICTIONS_CSV


def test_model(
    model,
    test_loader,
    test_idx,
    device,
    use_amp,
    label_map=LABEL_MAP,
    output_csv=PREDICTIONS_CSV,
):
    """Evaluate a model on test_loader, print metrics, and save predictions to CSV."""
    model.eval()
    all_preds, all_conf, all_labels = [], [], []

    with torch.no_grad():
        for images, labels_ in tqdm(test_loader, desc="Testing"):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images.to(device, non_blocking=True))
            probs = torch.softmax(outputs.float(), dim=1)
            all_preds.extend(probs.argmax(dim=1).cpu().numpy())
            all_conf.extend(probs.max(dim=1).values.cpu().numpy())
            all_labels.extend(labels_.numpy())

    # test_loader uses shuffle=False, so row order matches test_idx
    predictions_df = pd.DataFrame({
        "id": test_idx,
        "true_label": all_labels,
        "pred_label": all_preds,
        "confidence": all_conf,
    })
    predictions_df["true_name"] = predictions_df["true_label"].map(label_map)
    predictions_df["pred_name"] = predictions_df["pred_label"].map(label_map)

    if output_csv:
        predictions_df.to_csv(output_csv, index=False)
        print(f"Saved test predictions to '{output_csv}'")

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(
        all_labels,
        all_preds,
        target_names=[label_map[0], label_map[1]],
        digits=4,
    )

    print(predictions_df.head())
    print("\nConfusion matrix (rows = true, columns = predicted)")
    print(cm)
    print("\n" + report)
    return predictions_df, cm, report
