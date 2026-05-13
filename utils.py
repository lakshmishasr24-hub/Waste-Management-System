"""
utils.py — Helper utilities for the Waste Sorter project.

Contains:
    • draw_detections()  – Renders stylized bounding boxes on a frame.
    • FPSCounter         – Lightweight class that computes a smoothed FPS.
"""

import time
from typing import List, Tuple

import cv2
import numpy as np


# ────────────────────────────────────────────────────────────
# Color palette (BGR format — OpenCV convention)
# ────────────────────────────────────────────────────────────
CLASS_COLORS = {
    "dry_waste": (255, 150, 50),   # Blue-ish
    "wet_waste": (50, 200, 50),    # Green
    "e_waste":   (50, 50, 255),    # Red
}

# Fallback if an unknown class appears
_DEFAULT_COLOR = (200, 200, 200)


# ────────────────────────────────────────────────────────────
# Bounding-box drawing
# ────────────────────────────────────────────────────────────

def draw_detections(
    frame: np.ndarray,
    detections: List[dict],
    font_scale: float = 0.6,
    thickness: int = 2,
    label_padding: int = 6,
) -> np.ndarray:
    """Draw stylized bounding boxes with class labels on *frame*.

    Parameters
    ----------
    frame : np.ndarray
        BGR image (H × W × 3).
    detections : list[dict]
        Each dict must contain:
            - "bbox"  : (x1, y1, x2, y2)  pixel coordinates
            - "class" : str                class name
            - "conf"  : float              confidence score [0, 1]
    font_scale : float
        OpenCV font scale for the label text.
    thickness : int
        Line thickness for the rectangle and text outline.
    label_padding : int
        Pixels of padding around the label text background.

    Returns
    -------
    np.ndarray
        The annotated frame (modified in-place and also returned).
    """
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        cls_name: str = det["class"]
        conf: float = det["conf"]

        # Pick a per-class color (or fallback)
        color: Tuple[int, ...] = CLASS_COLORS.get(cls_name, _DEFAULT_COLOR)

        # --- Bounding box (rounded-corner effect via slight inset) ------
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # --- Small corner accents for a "tech" look ---------------------
        corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness + 1)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness + 1)
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness + 1)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness + 1)
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness + 1)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness + 1)
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness + 1)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness + 1)

        # --- Label background + text -----------------------------------
        label = f"{cls_name}  {conf:.0%}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )

        # Semi-transparent label background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x1, y1 - th - 2 * label_padding),
            (x1 + tw + 2 * label_padding, y1),
            color,
            cv2.FILLED,
        )
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        # White text on the colored background
        cv2.putText(
            frame,
            label,
            (x1 + label_padding, y1 - label_padding),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return frame


# ────────────────────────────────────────────────────────────
# FPS counter
# ────────────────────────────────────────────────────────────

class FPSCounter:
    """Exponentially-smoothed FPS counter.

    Usage
    -----
    >>> fps = FPSCounter()
    >>> while True:
    ...     fps.tick()
    ...     print(fps.get())          # e.g. 29.8
    ...     print(fps.format())       # e.g. "FPS: 29.8"
    """

    def __init__(self, smoothing: float = 0.9) -> None:
        """
        Parameters
        ----------
        smoothing : float
            Weight for exponential moving average (0–1).
            Higher → smoother but slower to react.
        """
        self._smoothing = smoothing
        self._prev_time: float = time.perf_counter()
        self._fps: float = 0.0

    def tick(self) -> None:
        """Call once per frame to update the internal FPS estimate."""
        now = time.perf_counter()
        dt = now - self._prev_time
        self._prev_time = now

        # Avoid division by zero on the very first frame
        instant_fps = 1.0 / dt if dt > 0 else 0.0

        if self._fps == 0.0:
            self._fps = instant_fps          # seed with first measurement
        else:
            self._fps = (
                self._smoothing * self._fps
                + (1.0 - self._smoothing) * instant_fps
            )

    def get(self) -> float:
        """Return the current smoothed FPS value."""
        return self._fps

    def format(self, decimals: int = 1) -> str:
        """Return a human-readable string like ``'FPS: 30.0'``."""
        return f"FPS: {self._fps:.{decimals}f}"


def draw_fps(
    frame: np.ndarray,
    fps_text: str,
    position: Tuple[int, int] = (15, 35),
    font_scale: float = 0.8,
    color: Tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Overlay the FPS string on the top-left of *frame*.

    Parameters
    ----------
    frame : np.ndarray
        BGR image.
    fps_text : str
        Pre-formatted string (e.g. from ``FPSCounter.format()``).
    position : tuple[int, int]
        (x, y) pixel position for the text origin.
    font_scale : float
        OpenCV font scale.
    color : tuple[int, int, int]
        BGR text color. Default is cyan.
    thickness : int
        Text stroke thickness.

    Returns
    -------
    np.ndarray
        Annotated frame.
    """
    # Black outline for readability on any background
    cv2.putText(
        frame, fps_text, position,
        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
        (0, 0, 0), thickness + 2, cv2.LINE_AA,
    )
    # Colored foreground
    cv2.putText(
        frame, fps_text, position,
        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
        color, thickness, cv2.LINE_AA,
    )
    return frame
