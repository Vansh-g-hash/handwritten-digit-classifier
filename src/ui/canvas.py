"""Isolated freehand-drawing input component.

This is the ONE place in the entire application that uses a non-pure-Python
frontend widget: ``streamlit-drawable-canvas`` (a maintained, Streamlit-native
package that wraps a small browser `<canvas>` element via Streamlit's
component protocol). It exists only because freehand mouse/touch/stylus
drawing has no reliable pure-Python-rendered equivalent in Streamlit.

Everything downstream of this component — preprocessing, inference,
explainability, reporting — is ordinary Python. If ``streamlit-drawable-canvas``
is ever unavailable (e.g. a constrained deployment target), :func:`draw_digit_canvas`
degrades to returning ``None`` and the caller shows a friendly fallback
message instead of crashing (see docs/ARCHITECTURE.md, "Draw a Digit flow").
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.config import CONFIG

try:
    from streamlit_drawable_canvas import st_canvas

    _CANVAS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when the optional dep is missing
    _CANVAS_AVAILABLE = False


def canvas_available() -> bool:
    return _CANVAS_AVAILABLE


def draw_digit_canvas(
    *,
    stroke_width: int | None = None,
    stroke_color: str | None = None,
    background_color: str | None = None,
    key: str = "digit_canvas",
) -> np.ndarray | None:
    """Render the drawing canvas and return an (H, W) uint8 grayscale array, or None."""
    if not _CANVAS_AVAILABLE:
        st.warning(
            "The drawing canvas component is unavailable in this environment. "
            "Please use the Upload Image page instead."
        )
        return None

    cfg = CONFIG.canvas
    result = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=stroke_width or cfg.default_stroke_width,
        stroke_color=stroke_color or cfg.default_stroke_color,
        background_color=background_color or cfg.default_background_color,
        height=cfg.canvas_size,
        width=cfg.canvas_size,
        drawing_mode="freedraw",
        key=key,
        display_toolbar=True,
    )
    if result is None or result.image_data is None:
        return None

    rgba = result.image_data.astype("float32")
    # Composite onto the chosen background colour, then take luminance -> grayscale.
    alpha = rgba[..., 3:4] / 255.0
    rgb = rgba[..., :3]
    bg_rgb = (
        np.array([0.0, 0.0, 0.0])
        if (background_color or cfg.default_background_color) == "#000000"
        else np.array([255.0, 255.0, 255.0])
    )
    composited = rgb * alpha + bg_rgb * (1 - alpha)
    gray = (0.299 * composited[..., 0] + 0.587 * composited[..., 1] + 0.114 * composited[..., 2]).astype(
        "uint8"
    )
    return gray
