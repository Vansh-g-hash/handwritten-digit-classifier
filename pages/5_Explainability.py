"""Model Explainability — Grad-CAM, saliency maps, integrated gradients, occlusion."""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from src.data.validator import validate_upload
from src.models.explainability import (
    ExplainabilityError,
    grad_cam,
    integrated_gradients,
    occlusion_sensitivity,
    vanilla_saliency,
)
from src.ui import components
from src.ui.bootstrap import require_model
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme

apply_theme("Explainability", page_icon="🧠")
render_sidebar()

components.hero(
    "🧠 Model Explainability",
    "See which pixels drove the model's decision using Grad-CAM, saliency maps, integrated "
    "gradients, and occlusion sensitivity.",
)

components.notice(
    "Attribution maps show statistical influence on the model's output. They do not prove "
    "reasoning or causation, and noisy maps should not be over-interpreted as definitive "
    "explanations. See docs/EXPLAINABILITY.md.",
    kind="info",
)

service = require_model()
uploaded = st.file_uploader(
    "Upload a digit image", type=["png", "jpg", "jpeg", "webp", "bmp"], key="explain_upload"
)

method = st.selectbox(
    "Explanation method", ["Grad-CAM", "Saliency map", "Integrated gradients", "Occlusion sensitivity"]
)


def _overlay(base: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    cmap = plt.get_cmap("inferno")
    colored = cmap(heatmap)[..., :3]
    base_rgb = np.stack([base] * 3, axis=-1)
    blended = 0.55 * base_rgb + 0.65 * colored
    return np.clip(blended, 0, 1)


if uploaded is not None and service is not None:
    validation = validate_upload(uploaded.getvalue(), uploaded.name)
    if not validation.is_valid:
        for e in validation.errors:
            components.notice(e, kind="danger")
        st.stop()

    pre, prediction = service.predict_from_gray_array(validation.gray)
    if pre.is_blank:
        components.notice("This image appears blank; nothing to explain.", kind="warning")
        st.stop()

    class_options = [tk.class_name for tk in prediction.top_k[:2]]
    if len(class_options) < 2:
        class_options = [prediction.predicted_class] + [
            c for c in map(str, range(10)) if c != prediction.predicted_class
        ][:1]

    st.markdown("##### Compare explanations for the top two predictions")
    cols = st.columns(2)
    model = service.loaded_model.model
    base_img = pre.model_input[..., 0]

    for col, class_name in zip(cols, class_options, strict=False):
        class_index = int(class_name)
        with col:
            st.markdown(f"**Class {class_name}**")
            try:
                if method == "Grad-CAM":
                    heatmap = grad_cam(model, pre.model_input, class_index)
                elif method == "Saliency map":
                    heatmap = vanilla_saliency(model, pre.model_input, class_index)
                elif method == "Integrated gradients":
                    heatmap = integrated_gradients(model, pre.model_input, class_index, steps=20)
                else:
                    heatmap = occlusion_sensitivity(
                        model, pre.model_input, class_index, patch_size=4, stride=4
                    )

                overlay = _overlay(base_img, heatmap)
                st.image(overlay, width=220, caption=f"{method} overlay")

                buf = io.BytesIO()
                Image.fromarray((overlay * 255).astype("uint8")).save(buf, format="PNG")
                st.download_button(
                    f"Download overlay ({class_name})",
                    buf.getvalue(),
                    f"digitvision_explain_{class_name}.png",
                    "image/png",
                    key=f"dl_{class_name}",
                )
            except ExplainabilityError as exc:
                components.notice(f"{method} could not be computed: {exc}", kind="warning")

    st.caption(
        "Brighter regions contributed more to the model's score for that class. Compare the "
        "two panels to see whether the model is looking at genuinely different strokes for "
        "its top two guesses, or the same region for both (a sign the digits are visually similar)."
    )

    with st.expander("What each method means"):
        st.markdown(
            "- **Grad-CAM** highlights regions in the last convolutional layer that most "
            "increase the class score — coarse but reliable.\n"
            "- **Saliency map** shows the raw gradient of the class score with respect to "
            "each pixel — fine-grained but can be noisy.\n"
            "- **Integrated gradients** accumulates gradients along a path from a blank "
            "image to the input — more stable than raw saliency.\n"
            "- **Occlusion sensitivity** measures how much the score drops when a patch is "
            "blacked out — intuitive but computationally heavier and blockier."
        )
else:
    components.empty_state("Upload a digit image above to generate an explanation.")

components.footer()
