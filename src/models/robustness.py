"""Controlled, deterministic image transformations for the Robustness Lab.

Every transform takes a (28, 28, 1) float32 [0, 1] array plus a
``severity`` in [0, 1] and returns a same-shaped array. These simulate a
narrow slice of real-world variation only (see docs/LIMITATIONS.md) — they
are not adversarial attacks, and nothing here targets any system other than
this local demo model.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

Transform = Callable[[np.ndarray, float, int], np.ndarray]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def rotate(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    angle = severity * 45.0
    size = image.shape[0]
    matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    rotated = cv2.warpAffine(  # type: ignore[call-overload]
        image[..., 0], matrix, (size, size), borderValue=0
    )
    return rotated[..., np.newaxis]


def translate(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    size = image.shape[0]
    shift = severity * size * 0.3
    matrix = np.array([[1, 0, shift], [0, 1, shift * 0.5]], dtype=np.float32)
    shifted = cv2.warpAffine(  # type: ignore[call-overload]
        image[..., 0], matrix, (size, size), borderValue=0
    )
    return shifted[..., np.newaxis]


def scale(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    size = image.shape[0]
    factor = 1.0 - severity * 0.5
    new_size = max(4, int(size * factor))
    small = cv2.resize(image[..., 0], (new_size, new_size), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), dtype=np.float32)
    off = (size - new_size) // 2
    canvas[off : off + new_size, off : off + new_size] = small
    return canvas[..., np.newaxis]


def gaussian_noise(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    rng = _rng(seed)
    noisy = image + rng.normal(0, severity * 0.4, size=image.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def salt_and_pepper(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    rng = _rng(seed)
    out = image.copy()
    amount = severity * 0.3
    mask = rng.random(image.shape[:2]) < amount
    salt = rng.random(image.shape[:2]) < 0.5
    out[mask & salt, 0] = 1.0
    out[mask & ~salt, 0] = 0.0
    return out


def blur(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    ksize = max(1, int(severity * 6) | 1)  # force odd
    if ksize <= 1:
        return image
    blurred = cv2.GaussianBlur(image[..., 0], (ksize, ksize), 0)
    return blurred[..., np.newaxis]


def reduce_contrast(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    factor = 1.0 - severity * 0.8
    mean = image.mean()
    adjusted = (image - mean) * factor + mean
    return np.clip(adjusted, 0.0, 1.0)


def change_brightness(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    delta = (severity - 0.5) * 0.6
    return np.clip(image + delta, 0.0, 1.0)


def thicken_stroke(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    ksize = max(1, int(severity * 3) + 1)
    kernel = np.ones((ksize, ksize), np.uint8)
    dilated = cv2.dilate(image[..., 0], kernel, iterations=1)
    return dilated[..., np.newaxis]


def thin_stroke(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    ksize = max(1, int(severity * 3) + 1)
    kernel = np.ones((ksize, ksize), np.uint8)
    eroded = cv2.erode(image[..., 0], kernel, iterations=1)
    return eroded[..., np.newaxis]


def partial_occlusion(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    rng = _rng(seed)
    size = image.shape[0]
    occ_size = int(severity * size * 0.5)
    if occ_size <= 0:
        return image
    out = image.copy()
    x = int(rng.integers(0, max(1, size - occ_size)))
    y = int(rng.integers(0, max(1, size - occ_size)))
    out[y : y + occ_size, x : x + occ_size, :] = 0.0
    return out


def invert(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    # Binary in nature: any severity > 0 fully inverts (polarity is not continuous).
    return (1.0 - image) if severity > 0 else image


def compression_artifacts(image: np.ndarray, severity: float, seed: int = 0) -> np.ndarray:
    quality = int(100 - severity * 90)
    quality = max(1, min(100, quality))
    img_u8 = (image[..., 0] * 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", img_u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return image
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return (decoded.astype(np.float32) / 255.0)[..., np.newaxis]


TRANSFORMS: dict[str, Transform] = {
    "rotation": rotate,
    "translation": translate,
    "scaling": scale,
    "gaussian_noise": gaussian_noise,
    "salt_and_pepper_noise": salt_and_pepper,
    "blur": blur,
    "contrast_reduction": reduce_contrast,
    "brightness_change": change_brightness,
    "stroke_thickening": thicken_stroke,
    "stroke_thinning": thin_stroke,
    "partial_occlusion": partial_occlusion,
    "inversion": invert,
    "compression_artifacts": compression_artifacts,
}

TRANSFORM_DESCRIPTIONS: dict[str, str] = {
    "rotation": "Rotates the digit up to +/-45 degrees at maximum severity.",
    "translation": "Shifts the digit diagonally within the frame.",
    "scaling": "Shrinks the digit, simulating a smaller or more distant drawing.",
    "gaussian_noise": "Adds sensor-like random noise across the whole image.",
    "salt_and_pepper_noise": "Randomly flips individual pixels fully black or white.",
    "blur": "Applies Gaussian blur, simulating an out-of-focus photo.",
    "contrast_reduction": "Compresses pixel values toward the mid-tone, reducing contrast.",
    "brightness_change": "Shifts overall brightness up or down.",
    "stroke_thickening": "Dilates the stroke, simulating a thicker pen.",
    "stroke_thinning": "Erodes the stroke, simulating a thinner or fainter pen.",
    "partial_occlusion": "Blacks out a random square region of the digit.",
    "inversion": "Flips black-on-white to white-on-black polarity.",
    "compression_artifacts": "Re-encodes the image at a low JPEG quality to introduce block artifacts.",
}
