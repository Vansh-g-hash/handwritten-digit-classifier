"""Programmatically generated test images for OOD / robustness / test fixtures.

Nothing here depends on any external dataset beyond MNIST digits already
loaded elsewhere. These generators produce: blank canvases, random noise,
letter-like strokes, geometric shapes, inverted/off-centre/tiny synthetic
digits, and simple multi-digit strips — all deterministic given a seed, so
they double as pytest fixtures (see tests/conftest.py) and as the "unusual
inputs" gallery used on the Robustness Lab / Model Monitoring pages.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

CANVAS = 100


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def blank_image(seed: int = 0) -> np.ndarray:
    return np.zeros((CANVAS, CANVAS), dtype=np.uint8)


def uniform_gray_image(seed: int = 0, value: int = 128) -> np.ndarray:
    return np.full((CANVAS, CANVAS), value, dtype=np.uint8)


def random_noise_image(seed: int = 0) -> np.ndarray:
    rng = _rng(seed)
    return rng.integers(0, 256, size=(CANVAS, CANVAS), dtype=np.uint8)


def salt_and_pepper_noise(image: np.ndarray, amount: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = _rng(seed)
    out = image.copy()
    mask = rng.random(image.shape) < amount
    salt = rng.random(image.shape) < 0.5
    out[mask & salt] = 255
    out[mask & ~salt] = 0
    return out


def geometric_shape_image(shape: str = "circle", seed: int = 0) -> np.ndarray:
    img = Image.new("L", (CANVAS, CANVAS), color=0)
    draw = ImageDraw.Draw(img)
    if shape == "circle":
        draw.ellipse((25, 25, 75, 75), outline=255, width=4)
    elif shape == "square":
        draw.rectangle((25, 25, 75, 75), outline=255, width=4)
    elif shape == "triangle":
        draw.polygon([(50, 20), (20, 80), (80, 80)], outline=255, width=4)
    elif shape == "line":
        draw.line((15, 50, 85, 50), fill=255, width=4)
    else:
        raise ValueError(f"Unknown shape: {shape}")
    return np.array(img, dtype=np.uint8)


def letter_like_image(letter: str = "A", seed: int = 0) -> np.ndarray:
    """A crude stroke-based approximation of a letter (no font dependency)."""
    img = Image.new("L", (CANVAS, CANVAS), color=0)
    draw = ImageDraw.Draw(img)
    if letter.upper() == "A":
        draw.line((50, 20, 20, 80), fill=255, width=5)
        draw.line((50, 20, 80, 80), fill=255, width=5)
        draw.line((32, 55, 68, 55), fill=255, width=5)
    elif letter.upper() == "X":
        draw.line((20, 20, 80, 80), fill=255, width=5)
        draw.line((80, 20, 20, 80), fill=255, width=5)
    else:
        draw.line((20, 20, 80, 80), fill=255, width=5)
    return np.array(img, dtype=np.uint8)


def tiny_digit_image(digit_array_28: np.ndarray, scale: float = 0.15, seed: int = 0) -> np.ndarray:
    """Paste a real 28x28 MNIST digit tiny and off-centre inside a larger canvas."""
    small_size = max(2, int(28 * scale))
    small = Image.fromarray((digit_array_28 * 255).astype(np.uint8)).resize((small_size, small_size))
    canvas = Image.new("L", (CANVAS, CANVAS), color=0)
    rng = _rng(seed)
    max_off = CANVAS - small_size - 1
    off_x = int(rng.integers(0, max(1, max_off)))
    off_y = int(rng.integers(0, max(1, max_off)))
    canvas.paste(small, (off_x, off_y))
    return np.array(canvas, dtype=np.uint8)


def off_center_digit_image(digit_array_28: np.ndarray, seed: int = 0) -> np.ndarray:
    small = Image.fromarray((digit_array_28 * 255).astype(np.uint8)).resize((40, 40))
    canvas = Image.new("L", (CANVAS, CANVAS), color=0)
    rng = _rng(seed)
    off_x = int(rng.integers(0, CANVAS - 40))
    off_y = int(rng.integers(0, CANVAS - 40))
    canvas.paste(small, (off_x, off_y))
    return np.array(canvas, dtype=np.uint8)


def inverted_digit_image(digit_array_28: np.ndarray) -> np.ndarray:
    """A real digit rendered dark-on-light (the polarity the original app mishandled)."""
    small = Image.fromarray((digit_array_28 * 255).astype(np.uint8)).resize((60, 60))
    canvas = Image.new("L", (CANVAS, CANVAS), color=255)
    inv = Image.eval(small, lambda p: 255 - p)
    canvas.paste(inv, (20, 20))
    return np.array(canvas, dtype=np.uint8)


def synthetic_digit_like(digit: int, seed: int = 0) -> np.ndarray:
    """Draw a crude vector-stroke digit (no MNIST dependency) — used purely
    for fast, offline unit tests where downloading MNIST is undesirable."""
    img = Image.new("L", (CANVAS, CANVAS), color=0)
    draw = ImageDraw.Draw(img)
    box = (20, 15, 80, 85)
    # Simple approach: draw the digit as text using PIL's default bitmap font,
    # scaled up, which is legible enough to be classified correctly by a
    # reasonably trained MNIST CNN in tests without needing network access.
    draw.rectangle(box, outline=0)
    try:
        from PIL import ImageFont

        font = ImageFont.load_default()
        draw.text((35, 30), str(digit), fill=255, font=font)
    except Exception:
        draw.text((35, 30), str(digit), fill=255)
    big = img.resize((CANVAS, CANVAS))
    return np.array(big, dtype=np.uint8)


def multi_digit_strip(digit_arrays_28: list[np.ndarray], gap: int = 10) -> np.ndarray:
    """Concatenate several 28x28 digits left-to-right with gaps, for the
    experimental multi-digit segmentation mode's tests."""
    tiles = [Image.fromarray((d * 255).astype(np.uint8)).resize((40, 40)) for d in digit_arrays_28]
    width = len(tiles) * 40 + (len(tiles) + 1) * gap
    height = 40 + 2 * gap
    canvas = Image.new("L", (width, height), color=0)
    x = gap
    for tile in tiles:
        canvas.paste(tile, (x, gap))
        x += 40 + gap
    return np.array(canvas, dtype=np.uint8)
