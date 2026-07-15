"""About, Privacy and Limitations."""

from __future__ import annotations

import streamlit as st

from src.constants import APP_NAME, APP_TAGLINE, APP_VERSION
from src.ui import components, content
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme
from src.utils.helpers import read_json
from src.utils.paths import METADATA_FILE

apply_theme("About", page_icon="ℹ️")
render_sidebar()

components.hero(f"ℹ️ About {APP_NAME}", APP_TAGLINE)

st.markdown("#### What this is")
st.markdown(
    f"{APP_NAME} (v{APP_VERSION}) is a computer-vision laboratory built around handwritten-digit "
    "recognition: a Streamlit application, a FastAPI service, and a CLI all sharing the same "
    "preprocessing and inference code, plus a reproducible training/evaluation pipeline. It exists "
    "to demonstrate practical, responsible machine-learning engineering — not to serve as a "
    "production identity, financial, or document-processing system."
)

st.markdown("#### Intended use")
st.markdown(content.INTENDED_USE)

st.markdown("#### Inappropriate use")
components.notice(content.INAPPROPRIATE_USE, kind="danger")

st.markdown("#### Limitations")
for bullet in content.LIMITATIONS_BULLETS:
    st.markdown(f"- {bullet}")

st.markdown("#### Privacy")
components.notice(content.PRIVACY_STATEMENT, kind="info")

st.markdown("#### Model trust and artifact provenance")
components.notice(content.MODEL_TRUST_STATEMENT, kind="info")

st.markdown("#### Security")
st.markdown(
    "- Uploaded images are validated and size-limited before decoding.\n"
    "- ZIP uploads are extracted with path-traversal, nested-archive, and archive-bomb protections.\n"
    "- CSV exports are protected against formula injection.\n"
    "- See `docs/SECURITY.md` for the full threat model and vulnerability-reporting process."
)

st.markdown("#### Documentation")
st.markdown(
    "This repository includes `docs/ARCHITECTURE.md`, `docs/MODEL_CARD.md`, `docs/DATA_CARD.md`, "
    "`docs/PREPROCESSING.md`, `docs/EXPLAINABILITY.md`, `docs/LIMITATIONS.md`, `docs/SECURITY.md`, "
    "and `docs/DEPLOYMENT.md` for full technical detail beyond this page."
)

if METADATA_FILE.exists():
    metadata = read_json(METADATA_FILE)
    st.markdown("#### Current model")
    st.json(
        {
            "model_version": metadata.get("model_version"),
            "architecture": metadata.get("architecture"),
            "training_date": metadata.get("training_date"),
            "test_accuracy": metadata.get("test_accuracy"),
        },
        expanded=False,
    )

st.markdown("#### Author and repository")
st.markdown(
    "Author: **Vansh Gupta** · Repository: "
    "[Vansh-g-hash/handwritten-digit-classifier](https://github.com/Vansh-g-hash/handwritten-digit-classifier) · "
    "License: MIT"
)

components.footer(read_json(METADATA_FILE).get("model_version") if METADATA_FILE.exists() else None)
