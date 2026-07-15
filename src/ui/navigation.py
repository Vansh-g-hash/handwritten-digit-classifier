"""Shared sidebar content: branding, model status, and a clear-session action."""

from __future__ import annotations

import streamlit as st

from src.constants import APP_NAME, APP_VERSION


def render_sidebar(model_version: str | None = None, test_accuracy: float | None = None) -> None:
    with st.sidebar:
        st.markdown(f"### 🔷 {APP_NAME}")
        st.caption(f"Platform version {APP_VERSION}")
        if model_version:
            st.markdown(f"**Model:** `{model_version}`")
        if test_accuracy is not None:
            st.markdown(f"**Test accuracy:** {test_accuracy * 100:.2f}%")
        st.markdown("---")
        st.caption(
            "Uploaded and drawn images are processed in memory for this session only "
            "and are not stored by default."
        )
        if st.button("Clear session data", use_container_width=True):
            preserved: dict[str, object] = {}
            st.session_state.clear()
            st.session_state.update(preserved)
            st.success("Session data cleared.")
            st.rerun()
