"""
train.py — Fine-tune YOLOv8 on the Waste Sorter dataset.

Usage
-----
    # Train with defaults (50 epochs, batch 16, imgsz 640)
    python train.py

    # Override hyperparameters
    python train.py --epochs 100 --batch-size 8 --imgsz 416

    # Use a different base model
    python train.py --model yolov8s.pt

The best checkpoint is automatically copied to  weights/best.pt
after training completes.
"""

import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO


# ────────────────────────────────────────────────────────────
# Project paths (relative to this script's location)
# ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_YAML = PROJECT_ROOT / "dataset" / "data.yaml"
WEIGHTS_DIR  = PROJECT_ROOT / "weights"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training hyperparameters."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 on the Waste Sorter dataset."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLO model to fine-tune (default: yolov8n.pt).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Mini-batch size (default: 16).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size in pixels (default: 640).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device string: '0' for GPU 0, 'cpu' for CPU, '' for auto.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader worker threads (default: 4).",
    )
    return parser.parse_args()


def validate_dataset() -> None:
    """Ensure the dataset YAML and image directories exist."""
    if not DATASET_YAML.exists():
        print(f"[ERROR] Dataset config not found at: {DATASET_YAML}")
        print("        Please create dataset/data.yaml and populate the")
        print("        images/ and labels/ sub-folders. See README.md.")
        sys.exit(1)

    # Quick sanity check for image directories
    for split in ("train", "val"):
        img_dir = PROJECT_ROOT / "dataset" / "images" / split
        if not img_dir.exists():
            print(f"[WARNING] Expected image directory missing: {img_dir}")
            print(f"          Training may fail if '{split}' data is required.")


def train(args: argparse.Namespace) -> None:
    """Run the YOLOv8 fine-tuning loop and save the best weights."""

    # ── 1. Validate dataset ─────────────────────────────────
    validate_dataset()

    # ── 2. Load base model ──────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Waste Sorter — YOLOv8 Training")
    print(f"{'='*60}")
    print(f"  Base model  : {args.model}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Batch size  : {args.batch_size}")
    print(f"  Image size  : {args.imgsz}")
    print(f"  Device      : {args.device or 'auto'}")
    print(f"  Dataset     : {DATASET_YAML}")
    print(f"{'='*60}\n")

    model = YOLO(args.model)

    # ── 3. Train ────────────────────────────────────────────
    results = model.train(
        data=str(DATASET_YAML),
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        device=args.device or None,      # None = auto-select
        workers=args.workers,
        project=str(PROJECT_ROOT / "runs"),
        name="waste_sorter",
        exist_ok=True,                   # overwrite previous run
        patience=10,                     # early stopping patience
        save=True,
        save_period=-1,                  # save only best & last
        verbose=True,
    )

    # ── 4. Copy best weights to /weights ────────────────────
    WEIGHTS_DIR.mkdir(exist_ok=True)

    # Ultralytics saves the best checkpoint here by default:
    best_src = Path(results.save_dir) / "weights" / "best.pt"
    best_dst = WEIGHTS_DIR / "best.pt"

    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"\n[✓] Best weights saved to: {best_dst}")
    else:
        print(f"\n[WARNING] best.pt not found at {best_src}.")
        print("          Check the training logs above for errors.")

    # Also copy last.pt for reference
    last_src = Path(results.save_dir) / "weights" / "last.pt"
    last_dst = WEIGHTS_DIR / "last.pt"
    if last_src.exists():
        shutil.copy2(last_src, last_dst)
        print(f"[✓] Last weights saved to:  {last_dst}")

    print("\nTraining complete. You can now run:")
    print("    python detect_live.py")


# ────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    train(args)
