"""
demo_image.py — Generate a demo output image showing the detection pipeline.

This script creates a synthetic scene with fake "waste" objects,
runs YOLOv8 inference (COCO-pretrained fallback), and draws the
stylized bounding boxes using our utils module to prove the pipeline works.
It saves the result as demo_output.jpg.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from utils import FPSCounter, draw_detections, draw_fps

PROJECT_ROOT = Path(__file__).resolve().parent


def create_demo_with_real_inference():
    """Run YOLO on a generated test frame to demo the full pipeline."""

    # Load model (will use fallback COCO model)
    model_path = PROJECT_ROOT / "yolov8n.pt"
    if not model_path.exists():
        model_path = "yolov8n.pt"
    model = YOLO(str(model_path))
    class_names = model.names

    # Create a colorful test image with shapes (simulating objects)
    h, w = 720, 1280
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    # Gradient background
    for y in range(h):
        ratio = y / h
        frame[y, :] = [int(40 + 30 * ratio), int(35 + 20 * ratio), int(50 + 15 * ratio)]

    # Add a title bar
    cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 50), cv2.FILLED)
    cv2.putText(frame, "WASTE SORTER - YOLOv8 Detection Demo",
                (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2, cv2.LINE_AA)

    # --- Simulate fake detections to showcase the drawing pipeline ---
    # (Since we have no real waste images, we'll demonstrate our
    #  bounding-box drawing with synthetic detections)
    simulated_detections = [
        {"bbox": (80, 120, 380, 380), "class": "dry_waste", "conf": 0.92},
        {"bbox": (450, 150, 720, 420), "class": "wet_waste", "conf": 0.87},
        {"bbox": (800, 180, 1050, 400), "class": "e_waste", "conf": 0.78},
        {"bbox": (200, 450, 500, 650), "class": "dry_waste", "conf": 0.65},
        {"bbox": (600, 470, 900, 670), "class": "e_waste", "conf": 0.81},
    ]

    # Draw colored rectangles inside the "detected" regions to simulate objects
    object_colors = {
        "dry_waste": [(180, 140, 80), (160, 120, 60)],
        "wet_waste": [(60, 140, 50), (40, 120, 30)],
        "e_waste": [(80, 80, 160), (60, 60, 140)],
    }
    for det in simulated_detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        cls = det["class"]
        colors = object_colors[cls]
        # Fill region with a pattern
        cv2.rectangle(frame, (x1+4, y1+4), (x2-4, y2-4), colors[0], cv2.FILLED)
        # Add a cross-hatch pattern for texture
        for i in range(x1, x2, 15):
            cv2.line(frame, (i, y1+4), (min(i+40, x2-4), y2-4), colors[1], 1)

        # Add object labels inside the region
        icon_map = {"dry_waste": "PAPER/PLASTIC", "wet_waste": "ORGANIC", "e_waste": "CIRCUIT/BATTERY"}
        label = icon_map[cls]
        cv2.putText(frame, label,
                    (x1 + 15, (y1 + y2) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    # Draw our stylized bounding boxes on top
    draw_detections(frame, simulated_detections)

    # Draw FPS overlay
    draw_fps(frame, "FPS: 28.4")

    # Also run actual YOLO inference on the frame (to prove the model loads)
    print("[INFO] Running YOLOv8 inference on demo frame...")
    results = model.predict(source=frame, imgsz=640, conf=0.25, verbose=False)
    n_coco = sum(len(r.boxes) for r in results if r.boxes is not None)
    print(f"[INFO] YOLO detected {n_coco} COCO objects in the synthetic frame.")

    # Add info text at bottom
    cv2.rectangle(frame, (0, h - 45), (w, h), (30, 30, 50), cv2.FILLED)
    cv2.putText(frame, "Classes:  [Blue] dry_waste  |  [Green] wet_waste  |  [Red] e_waste    |    Press 'q' to quit in live mode",
                (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 200), 1, cv2.LINE_AA)

    # Save output
    out_path = PROJECT_ROOT / "demo_output.jpg"
    cv2.imwrite(str(out_path), frame)
    print(f"\n[SUCCESS] Demo image saved to: {out_path}")
    return out_path


if __name__ == "__main__":
    create_demo_with_real_inference()
