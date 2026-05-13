"""
download_dataset.py — Generate a synthetic waste-sorting dataset.

Since public waste datasets (Roboflow, Kaggle) require API keys /
authentication, this script generates a synthetic dataset with
realistic-looking objects and proper YOLO annotations so you can
immediately train your model.

The generated dataset contains 3 classes:
    0: dry_waste   (paper/cardboard/plastic-like shapes)
    1: wet_waste   (organic/amorphous blobs)
    2: e_waste     (rectangular circuit/device-like shapes)

Usage:
    python download_dataset.py
    python download_dataset.py --train 300 --val 60
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

# ────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR  = PROJECT_ROOT / "dataset"

CLASS_NAMES  = {0: "dry_waste", 1: "wet_waste", 2: "e_waste"}
IMG_SIZE     = 640  # square images


# ────────────────────────────────────────────────────────────
# Drawing helpers for realistic-looking waste objects
# ────────────────────────────────────────────────────────────

def _random_bg(size: int = IMG_SIZE) -> np.ndarray:
    """Generate a random background (solid, gradient, or noisy)."""
    bg_type = random.choice(["solid", "gradient", "noisy", "textured"])
    img = np.zeros((size, size, 3), dtype=np.uint8)

    if bg_type == "solid":
        color = [random.randint(100, 240) for _ in range(3)]
        img[:] = color
    elif bg_type == "gradient":
        c1 = np.array([random.randint(80, 220) for _ in range(3)])
        c2 = np.array([random.randint(80, 220) for _ in range(3)])
        for y in range(size):
            ratio = y / size
            img[y, :] = (c1 * (1 - ratio) + c2 * ratio).astype(np.uint8)
    elif bg_type == "noisy":
        base = [random.randint(120, 200) for _ in range(3)]
        img[:] = base
        noise = np.random.randint(-30, 30, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    else:  # textured
        base = random.randint(130, 210)
        img[:] = [base, base - 10, base - 20]
        # Add grid lines
        for i in range(0, size, random.randint(20, 60)):
            cv2.line(img, (i, 0), (i, size), (base - 30, base - 30, base - 30), 1)
            cv2.line(img, (0, i), (size, i), (base - 30, base - 30, base - 30), 1)

    return img


def _draw_dry_waste(img: np.ndarray) -> list:
    """Draw paper/cardboard/plastic-like rectangular shapes."""
    bboxes = []
    n_objects = random.randint(1, 4)

    for _ in range(n_objects):
        w = random.randint(60, 200)
        h = random.randint(40, 180)
        x = random.randint(10, IMG_SIZE - w - 10)
        y = random.randint(10, IMG_SIZE - h - 10)

        # Distinct dry-waste colors (browns, beige, light blue)
        colors = [
            (180, 200, 220),  # cardboard beige
            (140, 160, 180),  # brown paper
            (200, 180, 150),  # light blue plastic
            (150, 150, 200),  # pinkish wrapper
            (220, 220, 200),  # white paper
            (100, 140, 180),  # kraft brown
        ]
        color = random.choice(colors)

        # Draw rectangle with slight rotation via polygon
        angle = random.uniform(-15, 15)
        center = (x + w // 2, y + h // 2)
        rect_pts = cv2.boxPoints(((center[0], center[1]), (w, h), angle))
        rect_pts = rect_pts.astype(np.int32)
        cv2.fillPoly(img, [rect_pts], color)
        cv2.polylines(img, [rect_pts], True, tuple(max(0, c - 40) for c in color), 2)

        # Add text-like lines inside (simulating printed text on paper)
        for ly in range(y + 10, y + h - 10, 8):
            lw = random.randint(20, w - 20)
            lx = x + random.randint(5, 15)
            cv2.line(img, (lx, ly), (lx + lw, ly),
                     tuple(max(0, c - 60) for c in color), 1)

        # Compute bounding box from rotated rectangle
        bx = max(0, int(rect_pts[:, 0].min()))
        by = max(0, int(rect_pts[:, 1].min()))
        bx2 = min(IMG_SIZE, int(rect_pts[:, 0].max()))
        by2 = min(IMG_SIZE, int(rect_pts[:, 1].max()))
        bboxes.append((0, bx, by, bx2, by2))

    return bboxes


def _draw_wet_waste(img: np.ndarray) -> list:
    """Draw organic/amorphous blob shapes."""
    bboxes = []
    n_objects = random.randint(1, 4)

    for _ in range(n_objects):
        cx = random.randint(80, IMG_SIZE - 80)
        cy = random.randint(80, IMG_SIZE - 80)
        r = random.randint(30, 90)

        # Organic colors (greens, browns, yellows)
        colors = [
            (40, 120, 50),    # dark green (vegetable)
            (30, 100, 70),    # green-brown
            (50, 140, 180),   # yellow-brown (banana peel)
            (60, 80, 140),    # reddish-brown
            (80, 160, 80),    # bright green
            (40, 90, 120),    # dark orange peel
        ]
        color = random.choice(colors)

        # Draw irregular blob using random polygon
        n_pts = random.randint(8, 16)
        angles = sorted([random.uniform(0, 2 * np.pi) for _ in range(n_pts)])
        pts = []
        for a in angles:
            dr = r * random.uniform(0.6, 1.3)
            px = int(cx + dr * np.cos(a))
            py = int(cy + dr * np.sin(a))
            pts.append([px, py])
        pts = np.array(pts, dtype=np.int32)

        cv2.fillPoly(img, [pts], color)
        # Add splotchy texture
        for _ in range(random.randint(3, 8)):
            sx = cx + random.randint(-r // 2, r // 2)
            sy = cy + random.randint(-r // 2, r // 2)
            sr = random.randint(3, 12)
            sc = tuple(min(255, c + random.randint(-30, 30)) for c in color)
            cv2.circle(img, (sx, sy), sr, sc, -1)

        bx = max(0, int(pts[:, 0].min()))
        by = max(0, int(pts[:, 1].min()))
        bx2 = min(IMG_SIZE, int(pts[:, 0].max()))
        by2 = min(IMG_SIZE, int(pts[:, 1].max()))
        if bx2 - bx > 15 and by2 - by > 15:
            bboxes.append((1, bx, by, bx2, by2))

    return bboxes


def _draw_e_waste(img: np.ndarray) -> list:
    """Draw circuit-board/device-like rectangular shapes."""
    bboxes = []
    n_objects = random.randint(1, 3)

    for _ in range(n_objects):
        w = random.randint(80, 200)
        h = random.randint(50, 160)
        x = random.randint(10, IMG_SIZE - w - 10)
        y = random.randint(10, IMG_SIZE - h - 10)

        # E-waste colors (dark greens, grays, blacks)
        colors = [
            (60, 80, 30),     # PCB green
            (50, 70, 40),     # dark green board
            (80, 80, 80),     # gray metal
            (40, 40, 50),     # dark device
            (70, 90, 50),     # olive PCB
        ]
        color = random.choice(colors)

        cv2.rectangle(img, (x, y), (x + w, y + h), color, cv2.FILLED)
        cv2.rectangle(img, (x, y), (x + w, y + h),
                      tuple(min(255, c + 30) for c in color), 2)

        # Add circuit traces
        for _ in range(random.randint(5, 15)):
            lx1 = random.randint(x + 5, x + w - 5)
            ly1 = random.randint(y + 5, y + h - 5)
            lx2 = random.randint(x + 5, x + w - 5)
            ly2 = random.randint(y + 5, y + h - 5)
            trace_color = (120, 180, 100) if random.random() > 0.5 else (100, 100, 150)
            cv2.line(img, (lx1, ly1), (lx2, ly2), trace_color, 1)

        # Add component dots (capacitors, chips)
        for _ in range(random.randint(3, 10)):
            cx = random.randint(x + 10, x + w - 10)
            cy = random.randint(y + 10, y + h - 10)
            cs = random.randint(3, 8)
            cc = random.choice([(200, 200, 200), (50, 50, 50), (100, 150, 200)])
            shape = random.choice(["circle", "rect"])
            if shape == "circle":
                cv2.circle(img, (cx, cy), cs, cc, -1)
            else:
                cv2.rectangle(img, (cx - cs, cy - cs), (cx + cs, cy + cs), cc, -1)

        bboxes.append((2, x, y, x + w, y + h))

    return bboxes


# ────────────────────────────────────────────────────────────
# Dataset generation
# ────────────────────────────────────────────────────────────

def generate_image() -> tuple:
    """Generate one synthetic image with random waste objects.

    Returns (image, list_of_bboxes) where each bbox is
    (class_id, x1, y1, x2, y2) in pixel coordinates.
    """
    img = _random_bg()
    bboxes = []

    # Randomly pick which classes appear in this image
    classes_present = random.sample([0, 1, 2], k=random.randint(1, 3))

    draw_fns = {0: _draw_dry_waste, 1: _draw_wet_waste, 2: _draw_e_waste}
    for cls_id in classes_present:
        bboxes.extend(draw_fns[cls_id](img))

    # Light augmentation: random brightness/contrast
    if random.random() > 0.5:
        alpha = random.uniform(0.8, 1.2)
        beta = random.randint(-20, 20)
        img = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)

    # Slight blur for realism
    if random.random() > 0.6:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    return img, bboxes


def bbox_to_yolo(class_id: int, x1: int, y1: int, x2: int, y2: int,
                 img_w: int = IMG_SIZE, img_h: int = IMG_SIZE) -> str:
    """Convert pixel bbox to YOLO normalized format string."""
    xc = ((x1 + x2) / 2.0) / img_w
    yc = ((y1 + y2) / 2.0) / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    # Clamp to [0, 1]
    xc = max(0.0, min(1.0, xc))
    yc = max(0.0, min(1.0, yc))
    w  = max(0.001, min(1.0, w))
    h  = max(0.001, min(1.0, h))
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def generate_split(split: str, count: int) -> None:
    """Generate images and labels for one split (train or val)."""
    img_dir   = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    # Remove old .gitkeep
    for gk in img_dir.glob(".gitkeep"):
        gk.unlink()
    for gk in label_dir.glob(".gitkeep"):
        gk.unlink()

    print(f"  Generating {count} {split} images...")

    for i in range(count):
        img, bboxes = generate_image()
        stem = f"waste_{split}_{i:04d}"

        # Save image
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)

        # Save YOLO label
        lines = [bbox_to_yolo(*bb) for bb in bboxes]
        (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")

        if (i + 1) % 50 == 0 or (i + 1) == count:
            print(f"    [{i+1}/{count}]")

    print(f"  [OK] {split}: {count} images -> {img_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic waste-sorting dataset."
    )
    parser.add_argument("--train", type=int, default=200,
                        help="Number of training images (default: 200)")
    parser.add_argument("--val", type=int, default=50,
                        help="Number of validation images (default: 50)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Waste Sorter - Synthetic Dataset Generator")
    print("=" * 60)
    print(f"  Classes: {list(CLASS_NAMES.values())}")
    print(f"  Image size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"  Train images: {args.train}")
    print(f"  Val images: {args.val}")
    print("=" * 60)

    generate_split("train", args.train)
    generate_split("val", args.val)

    # Count class distribution
    total_objects = {0: 0, 1: 0, 2: 0}
    for split in ("train", "val"):
        label_dir = DATASET_DIR / "labels" / split
        for txt_file in label_dir.glob("*.txt"):
            for line in txt_file.read_text().strip().split("\n"):
                if line.strip():
                    cls_id = int(line.split()[0])
                    total_objects[cls_id] += 1

    print("\n" + "=" * 60)
    print("  Dataset Summary")
    print("=" * 60)
    for cls_id, name in CLASS_NAMES.items():
        print(f"    {name:12s}: {total_objects[cls_id]:5d} objects")
    print(f"    {'TOTAL':12s}: {sum(total_objects.values()):5d} objects")
    print("=" * 60)

    print(f"\n  Dataset ready at: {DATASET_DIR}")
    print(f"  data.yaml:        {DATASET_DIR / 'data.yaml'}")
    print("\n  Next step: python train.py --epochs 30")


if __name__ == "__main__":
    main()
