"""Centralized visual theme: dark charcoal base, indigo/cyan accents.

Applied once per page via :func:`apply_theme`. Uses Streamlit's native
``st.set_page_config`` plus a single scoped CSS block — no brittle
selectors targeting Streamlit's internal DOM structure beyond stable,
documented class hooks (``data-testid``).
"""

from __future__ import annotations

import streamlit as st

from src.constants import APP_NAME

BG_BASE = "#0B0F19"
BG_SURFACE = "#121826"
BG_CARD = "#161D2E"
BORDER = "#232B3D"
TEXT_PRIMARY = "#E7EAF2"
TEXT_MUTED = "#9AA4B8"
ACCENT_INDIGO = "#6366F1"
ACCENT_CYAN = "#22D3EE"
ACCENT_VIOLET = "#A78BFA"
SUCCESS = "#34D399"
WARNING = "#FBBF24"
DANGER = "#F87171"

_CSS = f"""
<style>
.stApp {{
    background: {BG_BASE};
    color: {TEXT_PRIMARY};
}}
[data-testid="stSidebar"] {{
    background: {BG_SURFACE};
    border-right: 1px solid {BORDER};
}}
h1, h2, h3, h4 {{
    color: {TEXT_PRIMARY};
    letter-spacing: -0.01em;
}}
p, li, span, label {{
    color: {TEXT_PRIMARY};
}}
.dv-hero {{
    background: linear-gradient(135deg, rgba(99,102,241,0.18), rgba(34,211,238,0.10));
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 2rem 2rem;
    margin-bottom: 1.25rem;
}}
.dv-card {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    height: 100%;
}}
.dv-card h4 {{
    margin-top: 0;
    margin-bottom: 0.4rem;
}}
.dv-muted {{
    color: {TEXT_MUTED};
    font-size: 0.92rem;
}}
.dv-badge {{
    display: inline-block;
    padding: 0.18rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid {BORDER};
    margin-right: 0.4rem;
}}
.dv-badge-confident {{ background: rgba(52,211,153,0.14); color: {SUCCESS}; border-color: rgba(52,211,153,0.35); }}
.dv-badge-uncertain {{ background: rgba(251,191,36,0.14); color: {WARNING}; border-color: rgba(251,191,36,0.35); }}
.dv-badge-low {{ background: rgba(248,113,113,0.14); color: {DANGER}; border-color: rgba(248,113,113,0.35); }}
.dv-badge-neutral {{ background: rgba(148,163,184,0.12); color: {TEXT_MUTED}; }}
.dv-metric {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
}}
.dv-metric .value {{
    font-size: 1.6rem;
    font-weight: 700;
    color: {TEXT_PRIMARY};
}}
.dv-metric .label {{
    font-size: 0.82rem;
    color: {TEXT_MUTED};
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.dv-notice {{
    border-radius: 12px;
    padding: 0.85rem 1.1rem;
    border: 1px solid {BORDER};
    margin: 0.6rem 0;
}}
.dv-notice-info {{ background: rgba(99,102,241,0.10); border-color: rgba(99,102,241,0.3); }}
.dv-notice-warning {{ background: rgba(251,191,36,0.10); border-color: rgba(251,191,36,0.3); }}
.dv-notice-danger {{ background: rgba(248,113,113,0.10); border-color: rgba(248,113,113,0.3); }}
.dv-notice-success {{ background: rgba(52,211,153,0.10); border-color: rgba(52,211,153,0.3); }}
.dv-footer {{
    color: {TEXT_MUTED};
    font-size: 0.8rem;
    border-top: 1px solid {BORDER};
    padding-top: 0.8rem;
    margin-top: 2rem;
}}
div[data-testid="stButton"] > button, div[data-testid="stFormSubmitButton"] > button {{
    border-radius: 10px;
    border: 1px solid {ACCENT_INDIGO};
    background: linear-gradient(135deg, {ACCENT_INDIGO}, {ACCENT_VIOLET});
    color: white;
    font-weight: 600;
}}
div[data-testid="stButton"] > button:hover {{
    filter: brightness(1.08);
}}
</style>
"""


def apply_theme(page_title: str, page_icon: str = "🔷", layout: str = "wide") -> None:
    """Set page config and inject the shared CSS. Call once at the top of every page."""
    try:
        st.set_page_config(page_title=f"{page_title} · {APP_NAME}", page_icon=page_icon, layout=layout)
    except st.errors.StreamlitAPIException:
        pass  # set_page_config can only run once per session; safe to ignore on reruns.
    st.markdown(_CSS, unsafe_allow_html=True)
