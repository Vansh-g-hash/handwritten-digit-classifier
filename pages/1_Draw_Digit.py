"""Draw a Digit — freehand drawing input with full preprocessing visibility."""

from __future__ import annotations

import json

import numpy as np
import streamlit as st

from src.config import CONFIG
from src.services.report_service import build_single_prediction_report
from src.ui import components
from src.ui.bootstrap import require_model
from src.ui.canvas import canvas_available, draw_digit_canvas
from src.ui.charts import class_probability_bar_chart
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme

apply_theme("Draw a Digit", page_icon="✏️")
render_sidebar()

components.hero(
    "✏️ Draw a Digit",
    "Draw a single digit (0-9) and see every preprocessing stage before the model makes a prediction.",
)

service = require_model()

with st.expander("Drawing options", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        stroke_width = st.slider("Brush width", 6, 30, CONFIG.canvas.default_stroke_width)
    with c2:
        bg_choice = st.selectbox("Canvas background", ["Black (default)", "White"], index=0)
    with c3:
        deskew = st.checkbox("Apply deskewing", value=True)
    show_steps = st.checkbox("Show preprocessing steps", value=True)

background_color = "#000000" if bg_choice.startswith("Black") else "#FFFFFF"
stroke_color = "#FFFFFF" if background_color == "#000000" else "#000000"

st.markdown("#### Canvas")
if not canvas_available():
    components.notice(
        "The drawing canvas component isn't available in this environment. Please use "
        "the Upload Image page instead.",
        kind="warning",
    )
    st.stop()

drawing = draw_digit_canvas(
    stroke_width=stroke_width,
    stroke_color=stroke_color,
    background_color=background_color,
    key="draw_digit",
)

col_clear, col_predict = st.columns([1, 1])
predict_clicked = col_predict.button("🔮 Predict", type="primary", use_container_width=True)
if col_clear.button("🗑️ Clear canvas", use_container_width=True):
    st.rerun()

if predict_clicked:
    if drawing is None or service is None:
        components.notice("Draw a digit first, then click Predict.", kind="warning")
    else:
        pre, prediction = service.predict_from_gray_array(drawing, deskew=deskew)

        if pre.is_blank:
            components.notice(
                "The canvas looks blank or nearly blank. Draw a bolder digit and try again.",
                kind="warning",
            )
        else:
            for w in pre.warnings:
                components.notice(w, kind="warning")

            st.markdown("#### Result")
            components.prediction_summary(
                prediction.predicted_class,
                prediction.calibrated_probability,
                prediction.uncertainty.category,
                prediction.uncertainty.ood_status,
            )

            if prediction.uncertainty.category == "low_confidence":
                components.notice(
                    "Low-confidence prediction: the model is not confident about this digit. "
                    "Try redrawing it larger, bolder, or more centred.",
                    kind="danger",
                )

            st.markdown("##### Top 3 predictions")
            top3_cols = st.columns(3)
            for i, tk in enumerate(prediction.top_k[:3]):
                with top3_cols[i]:
                    components.metric_card(
                        f"#{i + 1}: {tk.class_name}", f"{tk.calibrated_probability * 100:.1f}%"
                    )

            st.markdown("##### Full class distribution")
            fig = class_probability_bar_chart(
                [str(i) for i in range(10)],
                prediction.calibrated_probabilities,
                "Calibrated probability by digit class",
            )
            st.pyplot(fig)
            st.caption(
                "This chart shows the model's calibrated probability for every possible digit, "
                "not just the top prediction. A tall single bar means the model is confident; "
                "several similar-height bars mean it's genuinely unsure between digits."
            )

            with st.expander("Why did the model choose this?"):
                st.markdown(
                    f"The model assigned **{prediction.calibrated_probability * 100:.1f}%** calibrated "
                    f"probability to digit **{prediction.predicted_class}**, with a confidence margin of "
                    f"**{prediction.uncertainty.margin:.3f}** over the second-best guess and a predictive "
                    f"entropy of **{prediction.uncertainty.entropy:.3f}** (0 = fully certain, "
                    f"{np.log(10):.2f} = maximally uncertain across all 10 classes). "
                    "Visit the Explainability page to see exactly which pixels influenced this decision."
                )

            if show_steps:
                st.markdown("##### Preprocessing pipeline")
                stage_order = [
                    "grayscale",
                    "inverted",
                    "binarized",
                    "cropped",
                    "resized",
                    "centered",
                    "deskewed",
                ]
                stage_cols = st.columns(len(stage_order))
                for col, stage in zip(stage_cols, stage_order, strict=False):
                    with col:
                        components.image_preview(
                            pre.stages[stage], stage.replace("_", " ").title(), width=110
                        )
                st.caption(
                    "Each stage: grayscale conversion, automatic polarity correction, Otsu "
                    "thresholding, bounding-box crop, aspect-ratio-preserving resize, "
                    "centre-of-mass centring, and optional deskewing."
                )

            st.markdown("##### Downloads")
            dl_cols = st.columns(3)
            processed_png = (prediction.calibrated_probabilities, pre.model_input)
            with dl_cols[0]:
                import io

                from PIL import Image

                buf = io.BytesIO()
                Image.fromarray((pre.model_input[..., 0] * 255).astype("uint8")).save(buf, format="PNG")
                st.download_button(
                    "Processed image (PNG)", buf.getvalue(), "digitvision_processed.png", "image/png"
                )
            with dl_cols[1]:
                payload = {
                    "predicted_class": prediction.predicted_class,
                    "calibrated_probability": prediction.calibrated_probability,
                    "raw_probability": prediction.raw_probability,
                    "top_k": [tk.model_dump() for tk in prediction.top_k],
                    "uncertainty": prediction.uncertainty.model_dump(),
                    "model_version": prediction.model_version,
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

components.footer()
