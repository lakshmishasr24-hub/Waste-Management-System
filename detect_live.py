"""
detect_live.py - Real-time waste detection from a live webcam feed.

Usage:  python detect_live.py
        python detect_live.py --weights weights/best.pt --camera 1 --conf 0.4

Controls: q / ESC to quit.
"""

import argparse
import sys
from pathlib import Path
from typing import List

import cv2
from ultralytics import YOLO
from utils import FPSCounter, draw_detections, draw_fps

PROJECT_ROOT = Path(__file__).resolve().parent
CUSTOM_WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"
FALLBACK_MODEL = "yolov8n.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time waste detection.")
    p.add_argument("--weights", type=str, default=str(CUSTOM_WEIGHTS))
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    return p.parse_args()


def load_model(weights_path: str) -> YOLO:
    """Load YOLO model with fallback to pretrained yolov8n."""
    path = Path(weights_path)
    if path.exists():
        print(f"[OK] Loading custom model: {path}")
        return YOLO(str(path))
    print("=" * 60)
    print("  WARNING: Custom weights not found!")
    print(f"  Expected: {path}")
    print(f"  Falling back to {FALLBACK_MODEL} (COCO-pretrained)")
    print("  Train first with:  python train.py")
    print("=" * 60)
    return YOLO(FALLBACK_MODEL)


def parse_results(results, class_names: dict) -> List[dict]:
    """Convert Ultralytics Results to list of dicts."""
    dets = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            dets.append({
                "bbox": (x1, y1, x2, y2),
                "class": class_names.get(cls_id, f"class_{cls_id}"),
                "conf": conf,
            })
    return dets


def main() -> None:
    args = parse_args()
    model = load_model(args.weights)
    class_names = model.names

    # Open webcam
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print(f"[OK] Webcam opened (camera {args.camera})")
    print(f"[OK] Conf >= {args.conf} | imgsz={args.imgsz}")
    print("Press 'q' or ESC to quit.\n")

    fps_counter = FPSCounter(smoothing=0.92)
    window = "Waste Sorter - Real-Time Detection"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame grab failed, retrying...")
                continue

            # YOLOv8 inference
            results = model.predict(
                source=frame, imgsz=args.imgsz,
                conf=args.conf, verbose=False,
            )

            # Draw detections and FPS
            dets = parse_results(results, class_names)
            draw_detections(frame, dets)
            fps_counter.tick()
            draw_fps(frame, fps_counter.format())

            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("\n[OK] Quitting...")
                break
    except KeyboardInterrupt:
        print("\n[OK] Interrupted...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[OK] Camera released. Goodbye!")


if __name__ == "__main__":
    main()
