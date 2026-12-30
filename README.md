# AI vs Real Image Classifier (EfficientNetV2-S)

A modular Python implementation of the `AI_vs_Real_Classifier_Fixed (2).ipynb` notebook. It fine-tunes a pretrained `tf_efficientnetv2_s.in21k_ft_in1k` model from `timm` to classify images as **AI-generated (`0`)** or **Real (`1`)** using the Hugging Face dataset `Parveshiiii/AI-vs-Real`.

## Project Structure

```text
image model/
├── AI_vs_Real_Classifier_Fixed (2).ipynb   # Original Colab notebook
├── main.py                                  # CLI entry point for all workflows
├── requirements.txt                         # Python dependencies
├── README.md                                # Project documentation
└── src/
    ├── __init__.py
    ├── config.py                            # Settings, paths, seed, and device setup
    ├── data.py                              # Dataset wrapper, transforms, splits, and DataLoaders
    ├── model.py                             # Model creation, loss/optimizer/scheduler, checkpoint loader
    ├── train.py                             # Training loop, validation, early stopping, and resume
    ├── evaluate.py                          # Held-out test evaluation and CSV export
    ├── predict.py                           # Single-image inference helper
    └── visualize.py                         # Sample image saving/grid and training curve plotting
```

## Module Overview

| File | Responsibility |
| --- | --- |
| `src/config.py` | Holds all hyperparameters, dataset settings, label mapping (`0: AI-generated`, `1: Real`), and output paths, plus `set_seed()` and `get_device()`. |
| `src/data.py` | Defines `CustomDataset` (handles PIL images and raw image bytes), Albumentations `get_transforms()`, and `load_and_split_data()` (stratified 70/15/15 split on labels only, overlap checks, balanced class weights from the train split, and PyTorch `DataLoader`s). |
| `src/model.py` | Builds the EfficientNetV2-S model (`build_model()`), configures `CrossEntropyLoss` with class weights, `AdamW`, `CosineAnnealingLR`, and `GradScaler` (`build_training_components()`), and loads saved weights (`load_best_model()`). |
| `src/train.py` | Implements `train_one_epoch()`, `evaluate()`, and `train_model()` with mixed precision (`torch.autocast`), gradient clipping, best-checkpoint saving by validation macro F1, full resume state (`last_checkpoint.pth`), and early stopping. |
| `src/evaluate.py` | Runs a single final pass over the test set (`test_model()`), prints the confusion matrix and classification report, and writes `test_predictions.csv`. |
| `src/predict.py` | Runs inference on a single image (`predict_image()`) and can pick a random image from `saved_images/` (`pick_sample_image()`). |
| `src/visualize.py` | Saves sample test images per class (`save_test_samples()`), plots a random dataset grid (`show_random_samples()`), and plots loss, accuracy/F1, and learning-rate curves (`plot_history()`). |
| `main.py` | Ties all modules together behind simple `--mode` CLI commands. |

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

> On GPU machines, install the CUDA-enabled build of `torch` matching your environment if needed.

## Usage

Run everything end to end (save sample test images, train, save training curves, and evaluate on the test set):

```bash
python main.py --mode all --no-show
```

Run individual steps:

```bash
# Train and evaluate (resumes automatically if checkpoints/last_checkpoint.pth exists)
python main.py --mode train --epochs 10 --batch-size 16 --lr 1e-4 --no-show

# Start training from scratch
python main.py --mode train --no-resume --no-show

# Evaluate the best saved model on the test set
python main.py --mode eval

# Save 20 test images per class to saved_images/
python main.py --mode save-samples

# Predict a single image
python main.py --mode predict --image path/to/image.jpg

# Predict a random image from saved_images/
python main.py --mode predict
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--mode` | `all` | One of `all`, `train`, `eval`, `predict`, `save-samples`. |
| `--image` | `None` | Image path for `--mode predict` (random saved test image if omitted). |
| `--epochs` | `10` | Number of training epochs. |
| `--batch-size` | `16` | DataLoader batch size. |
| `--lr` | `1e-4` | Initial learning rate for `AdamW`. |
| `--no-resume` | `False` | Ignore `checkpoints/last_checkpoint.pth` and train from scratch. |
| `--no-show` | `False` | Save plots without opening interactive matplotlib windows. |

## Default Configuration (`src/config.py`)

| Setting | Value |
| --- | --- |
| `DATASET_NAME` | `Parveshiiii/AI-vs-Real` |
| `MODEL_NAME` | `tf_efficientnetv2_s.in21k_ft_in1k` |
| `IMG_SIZE` | `384` |
| `VAL_SIZE` / `TEST_SIZE` | `0.15` / `0.15` (stratified, 70/15/15 split) |
| `BATCH_SIZE` | `16` |
| `NUM_EPOCHS` | `10` |
| `LR` / `MIN_LR` | `1e-4` / `1e-6` (`CosineAnnealingLR`) |
| `WEIGHT_DECAY` | `1e-2` (`AdamW`) |
| `PATIENCE` | `3` (monitored on validation macro F1) |
| `GRAD_CLIP` | `1.0` |
| `SEED` | `42` |

## Generated Outputs

Running the pipeline creates:

- `checkpoints/best_model.pth` — Best model weights (highest validation macro F1)
- `checkpoints/last_checkpoint.pth` — Full resume checkpoint (model, optimizer, scheduler, scaler, history, epoch)
- `training_curves.png` — Loss, accuracy/F1, and learning rate plots
- `test_predictions.csv` — Test set predictions (`id`, `true_label`, `pred_label`, `confidence`, `true_name`, `pred_name`)
- `saved_images/AI/` and `saved_images/Real/` — Held-out sample images for quick prediction checks

## Key Improvements Preserved from the Notebook

- Smooth `CosineAnnealingLR` schedule instead of aggressive `StepLR(gamma=0.1)`
- `AdamW` decoupled weight decay instead of `Adam`
- Class-weighted `CrossEntropyLoss` computed from the training split only
- Stratified splitting on the label column without decoding images upfront
- Best model selection by macro F1 to account for class imbalance
- Automatic mixed precision (CUDA) and gradient clipping (`1.0`)
- Checkpoint/resume support and early stopping
- Held-out test set evaluated once at the end

## Reference Results (from the Original Notebook Run)

- **Dataset size:** 13,999 images (`9,799` train / `2,100` val / `2,100` test)
- **Class balance `[AI, Real]`:** train `[2333, 7466]`, val `[500, 1600]`, test `[500, 1600]`
- **Class weights `[AI, Real]`:** `[2.1001, 0.6562]`
- **Model parameters:** 20.18M
- **Best validation macro F1:** `1.0000` (epoch 9)
- **Test accuracy:** `0.9986` (`2,097 / 2,100`)
- **Test macro F1:** `0.9980`
- **Confusion matrix (rows = true, cols = pred):**

```text
[[ 499    1]
 [   2 1598]]
```

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| AI-generated | 0.9960 | 0.9980 | 0.9970 | 500 |
| Real | 0.9994 | 0.9988 | 0.9991 | 1600 |
