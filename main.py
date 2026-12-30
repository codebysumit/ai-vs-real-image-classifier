"""Entry point for training, evaluating, and predicting with the AI vs Real classifier."""

import argparse

import matplotlib.pyplot as plt
from PIL import Image

from src import config
from src.data import load_and_split_data
from src.evaluate import test_model
from src.model import build_model, build_training_components, load_best_model
from src.predict import pick_sample_image, predict_image
from src.train import train_model
from src.visualize import plot_history, save_test_samples


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI vs Real Image Classifier (EfficientNetV2-S)"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "train", "eval", "predict", "save-samples"],
        default="all",
        help="Pipeline step to run (default: all).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to a single image for --mode predict.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.NUM_EPOCHS,
        help=f"Number of training epochs (default: {config.NUM_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help=f"Batch size (default: {config.BATCH_SIZE}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=config.LR,
        help=f"Learning rate (default: {config.LR}).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start training from scratch instead of resuming from the last checkpoint.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots without opening interactive matplotlib windows.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config.set_seed(config.SEED)
    device, use_amp, num_workers = config.get_device()
    print(f"Device: {device} | Mixed precision: {use_amp} | Workers: {num_workers}")

    if args.mode == "predict":
        image_path = args.image or pick_sample_image(config.OUTPUT_DIR)
        best_model = load_best_model(
            best_path=config.BEST_PATH,
            model_name=config.MODEL_NAME,
            num_classes=config.NUM_CLASSES,
            device=device,
        )
        predict_image(
            image_path=image_path,
            model=best_model,
            device=device,
            use_amp=use_amp,
            img_size=config.IMG_SIZE,
            label_map=config.LABEL_MAP,
        )
        if not args.no_show:
            plt.imshow(Image.open(image_path))
            plt.axis("off")
            plt.show()
        return

    data = load_and_split_data(
        batch_size=args.batch_size,
        num_workers=num_workers,
    )

    if args.mode in ("save-samples", "all"):
        save_test_samples(
            data["test_split"],
            data["test_idx"],
            data["labels"],
            output_dir=config.OUTPUT_DIR,
            save_per_class=config.SAVE_PER_CLASS,
        )
        if args.mode == "save-samples":
            return

    if args.mode in ("train", "all"):
        model = build_model(
            model_name=config.MODEL_NAME,
            num_classes=config.NUM_CLASSES,
            pretrained=True,
            device=device,
        )
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Model: {config.MODEL_NAME} | Parameters: {n_params:.2f} million")

        loss_fn, optimizer, scheduler, scaler = build_training_components(
            model=model,
            class_weights=data["class_weights"],
            device=device,
            use_amp=use_amp,
            lr=args.lr,
            weight_decay=config.WEIGHT_DECAY,
            num_epochs=args.epochs,
            min_lr=config.MIN_LR,
        )
        history = train_model(
            model=model,
            train_loader=data["train_loader"],
            val_loader=data["val_loader"],
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            num_epochs=args.epochs,
            patience=config.PATIENCE,
            grad_clip=config.GRAD_CLIP,
            resume=not args.no_resume,
            best_path=config.BEST_PATH,
            last_path=config.LAST_PATH,
        )
        plot_history(history, save_path=config.CURVES_PATH, show=not args.no_show)

    if args.mode in ("eval", "train", "all"):
        best_model = load_best_model(
            best_path=config.BEST_PATH,
            model_name=config.MODEL_NAME,
            num_classes=config.NUM_CLASSES,
            device=device,
        )
        test_model(
            model=best_model,
            test_loader=data["test_loader"],
            test_idx=data["test_idx"],
            device=device,
            use_amp=use_amp,
            label_map=config.LABEL_MAP,
            output_csv=config.PREDICTIONS_CSV,
        )


if __name__ == "__main__":
    main()
