"""Upload an Image — robust single-image upload workflow with quality diagnostics."""

from __future__ import annotations

import io
import json

import streamlit as st
from PIL import Image

from src.config import CONFIG
from src.data.validator import looks_like_multiple_digits, validate_upload
from src.services.report_service import build_single_prediction_report
from src.ui import components
from src.ui.bootstrap import require_model
from src.ui.charts import class_probability_bar_chart
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme

apply_theme("Upload Image", page_icon="🖼️")
render_sidebar()

components.hero(
    "🖼️ Upload an Image",
    "Upload a photo or scan of a single handwritten digit. Formats: PNG, JPEG, WEBP, BMP.",
)

service = require_model()

with st.expander("Advanced options", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        invert_choice = st.selectbox(
            "Inversion", ["Auto-detect (default)", "Force invert", "Force no invert"]
        )
    with c2:
        use_manual_threshold = st.checkbox("Manual threshold", value=False)
    with c3:
        threshold_value = st.slider(
            "Threshold", 0, 255, CONFIG.preprocessing.manual_threshold, disabled=not use_manual_threshold
        )
    deskew = st.checkbox("Apply deskewing", value=True)

manual_invert = {"Force invert": True, "Force no invert": False}.get(invert_choice)
manual_threshold = threshold_value if use_manual_threshold else None

uploaded = st.file_uploader(
    "Choose an image of a single digit",
    type=[ext.lstrip(".") for ext in CONFIG.upload.allowed_extensions],
)

if uploaded is not None and service is not None:
    data = uploaded.getvalue()
    validation = validate_upload(data, uploaded.name)

    if not validation.is_valid:
        for err in validation.errors:
            components.notice(err, kind="danger")
        st.stop()

    for w in validation.warnings:
        components.notice(w, kind="warning")

    col_img, col_diag = st.columns([1, 1])
    with col_img:
        st.markdown("##### Original upload")
        st.image(Image.open(io.BytesIO(data)), width=220)
    with col_diag:
        st.markdown("##### Image-quality diagnostics")
        diag = validation.diagnostics
        if diag:
            d1, d2 = st.columns(2)
            with d1:
                components.metric_card("Resolution", f"{diag.width}x{diag.height}")
                components.metric_card("Contrast", f"{diag.contrast:.1f}")
            with d2:
                components.metric_card("Foreground ratio", f"{diag.foreground_ratio * 100:.1f}%")
                components.metric_card("Blur score", f"{diag.blur_score:.1f}", "Higher = sharper")

    pre, prediction = service.predict_from_gray_array(
        validation.gray, manual_invert=manual_invert, manual_threshold=manual_threshold, deskew=deskew
    )

    if pre.is_blank:
        components.notice(
            "No meaningful foreground was detected in this image — it may be blank, "
            "extremely low-contrast, or the threshold may need adjustment above.",
            kind="danger",
        )
        st.stop()

    for w in pre.warnings:
        components.notice(w, kind="warning")

    n_components = looks_like_multiple_digits(pre.stages["binarized"])
    if n_components > 1:
        components.notice(
            f"Detected {n_components} separate foreground regions — this may be more than one "
            "digit, noise, or a fragmented stroke. This app assumes a single digit; try the "
            "experimental Batch Recognition multi-digit mode for sequences.",
            kind="warning",
        )

    st.markdown("#### Result")
    components.prediction_summary(
        prediction.predicted_class,
        prediction.calibrated_probability,
        prediction.uncertainty.category,
        prediction.uncertainty.ood_status,
    )

    st.markdown("##### Top 3 predictions")
    cols = st.columns(3)
    for i, tk in enumerate(prediction.top_k[:3]):
        with cols[i]:
            components.metric_card(f"#{i + 1}: {tk.class_name}", f"{tk.calibrated_probability * 100:.1f}%")

    fig = class_probability_bar_chart(
        [str(i) for i in range(10)],
        prediction.calibrated_probabilities,
        "Calibrated probability by digit class",
    )
    st.pyplot(fig)
    st.caption("Every bar is the model's calibrated probability for that digit — not just the winning class.")

    st.markdown("##### Preprocessing pipeline")
    stage_order = ["grayscale", "inverted", "binarized", "cropped", "resized", "centered", "deskewed"]
    stage_cols = st.columns(len(stage_order))
    for col, stage in zip(stage_cols, stage_order, strict=False):
        with col:
            components.image_preview(pre.stages[stage], stage.replace("_", " ").title(), width=100)

    st.markdown("##### Downloads")
    dl_cols = st.columns(3)
    with dl_cols[0]:
        buf = io.BytesIO()
        Image.fromarray((pre.model_input[..., 0] * 255).astype("uint8")).save(buf, format="PNG")
        st.download_button("Processed image (PNG)", buf.getvalue(), "digitvision_processed.png", "image/png")
    with dl_cols[1]:
        payload = {
            "predicted_class": prediction.predicted_class,
            "calibrated_probability": prediction.calibrated_probability,
            "top_k": [tk.model_dump() for tk in prediction.top_k],
            "uncertainty": prediction.uncertainty.model_dump(),
        }
        st.download_button(
            "Prediction (JSON)",
            json.dumps(payload, indent=2),
            "digitvision_prediction.json",
            "application/json",
        )
    with dl_cols[2]:
        pdf_bytes = build_single_prediction_report(prediction, model_input=pre.model_input)
        st.download_button("PDF report", pdf_bytes, "digitvision_report.pdf", "application/pdf")
else:
    components.empty_state("Upload an image above to get started.")

components.footer()
