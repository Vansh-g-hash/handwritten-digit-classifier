"""Experimental multiple-digit segmentation using classical computer vision.

This is explicitly experimental and heuristic — it is a connected-component
segmenter, not a trained detector, and it will fail on touching or
overlapping digits (see docs/LIMITATIONS.md). It exists to demonstrate a
reasonable classical-CV approach to sequence recognition, not to claim
OCR-level reliability.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.data.preprocessing import detect_and_fix_inversion


@dataclass
class DigitSegment:
    bbox: tuple[int, int, int, int]  # x, y, w, h
    crop: np.ndarray  # grayscale uint8 crop, original polarity (bright-on-dark)


def segment_digits(gray_u8: np.ndarray, min_component_area: int = 40) -> list[DigitSegment]:
    """Find candidate digit regions, left-to-right, using connected components.

    Returns crops in MNIST polarity (bright digit on dark background), ready
    to be passed individually through :func:`src.data.preprocessing.preprocess_digit`.
    """
    fixed, _ = detect_and_fix_inversion(gray_u8.astype(np.float32))
    fixed_u8 = np.clip(fixed, 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(fixed_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for i in range(1, num_labels):  # skip background
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_component_area:
            continue
        x, y, w, h = (
            stats[i, cv2.CC_STAT_LEFT],
            stats[i, cv2.CC_STAT_TOP],
            stats[i, cv2.CC_STAT_WIDTH],
            stats[i, cv2.CC_STAT_HEIGHT],
        )
        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])  # left to right

    segments = []
    pad = 4
    h_img, w_img = fixed_u8.shape
    for x, y, w, h in boxes:
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        crop = fixed_u8[y0:y1, x0:x1]
        segments.append(DigitSegment(bbox=(x, y, w, h), crop=crop))
    return segments
