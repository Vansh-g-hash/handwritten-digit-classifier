"""Reusable Streamlit components: hero, card, badge, metric, notice, etc.

Every component here is a thin wrapper around ``st.markdown`` with the
shared CSS classes from ``src/ui/theme.py`` plus native Streamlit widgets
where interactivity is needed. Colour is never the only confidence signal —
badges always pair colour with a text label.
"""

from __future__ import annotations

import numpy as np
import streamlit as st
from PIL import Image

_BADGE_CLASS = {
    "confident": "dv-badge-confident",
    "uncertain": "dv-badge-uncertain",
    "low_confidence": "dv-badge-low",
    "likely_in_distribution": "dv-badge-confident",
    "possibly_out_of_distribution": "dv-badge-low",
}


def hero(title: str, subtitle: str, tagline: str | None = None) -> None:
    tagline_html = f'<p class="dv-muted" style="margin-top:0.75rem;">{tagline}</p>' if tagline else ""
    st.markdown(
        f"""
        <div class="dv-hero">
            <h1 style="margin-bottom:0.35rem;">{title}</h1>
            <p style="font-size:1.05rem; margin-bottom:0;">{subtitle}</p>
            {tagline_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, body: str, icon: str = "") -> None:
    st.markdown(
        f"""
        <div class="dv-card">
            <h4>{icon} {title}</h4>
            <p class="dv-muted">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge(label: str, category: str) -> str:
    """Return badge HTML (caller embeds it, e.g. inside a table cell)."""
    css_class = _BADGE_CLASS.get(category, "dv-badge-neutral")
    return f'<span class="dv-badge {css_class}">{label}</span>'


def render_badge(label: str, category: str) -> None:
    st.markdown(badge(label, category), unsafe_allow_html=True)


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    help_html = f'<div class="dv-muted" style="margin-top:0.2rem;">{help_text}</div>' if help_text else ""
    st.markdown(
        f"""
        <div class="dv-metric">
            <div class="value">{value}</div>
            <div class="label">{label}</div>
            {help_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def notice(message: str, kind: str = "info") -> None:
    """kind: info | warning | danger | success"""
    icon = {"info": "ℹ️", "warning": "⚠️", "danger": "⛔", "success": "✅"}.get(kind, "ℹ️")
    st.markdown(
        f'<div class="dv-notice dv-notice-{kind}">{icon} {message}</div>',
        unsafe_allow_html=True,
    )


def image_preview(arr: np.ndarray, caption: str, width: int = 160) -> None:
    """Render a (H, W) or (H, W, 1) float [0,1] or uint8 array as a small preview."""
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 1)
        arr = (arr * 255).astype("uint8")
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    img = Image.fromarray(arr)
    st.image(img, caption=caption, width=width)


def prediction_summary(
    predicted_class: str, calibrated_probability: float, category: str, ood_status: str
) -> None:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(
            f'<div class="dv-metric"><div class="value" style="font-size:2.4rem;">{predicted_class}</div>'
            f'<div class="label">Predicted digit</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        metric_card("Calibrated confidence", f"{calibrated_probability * 100:.1f}%")
        render_badge(category.replace("_", " ").title(), category)
        render_badge(ood_status.replace("_", " ").title(), ood_status)


def section_divider() -> None:
    st.markdown("<hr style='border-color:#232B3D; margin: 1.4rem 0;'>", unsafe_allow_html=True)


def footer(model_version: str | None = None) -> None:
    version_text = f" · Model version {model_version}" if model_version else ""
    st.markdown(
        f'<div class="dv-footer">DigitVision Lab is an educational computer-vision demo. '
        f"Predictions are not guaranteed to be correct and this system is not validated for "
        f"high-stakes use.{version_text}</div>",
        unsafe_allow_html=True,
    )


def loading_state(message: str = "Running inference...") -> st.spinner:
    return st.spinner(message)


def empty_state(message: str) -> None:
    st.markdown(
        f'<div class="dv-notice dv-notice-info" style="text-align:center; padding:2rem;">{message}</div>',
        unsafe_allow_html=True,
    )
