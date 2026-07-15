"""Robustness Lab — interactive, deterministic perturbation testing."""

from __future__ import annotations

import csv
import io

import streamlit as st

from src.data.validator import validate_upload
from src.models.robustness import TRANSFORM_DESCRIPTIONS, TRANSFORMS
from src.ui import components
from src.ui.bootstrap import require_model
from src.ui.charts import robustness_curve
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme

apply_theme("Robustness Lab", page_icon="🛡️")
render_sidebar()

components.hero(
    "🛡️ Robustness Lab",
    "Apply controlled, deterministic transformations to a digit and see how the prediction "
    "and confidence change.",
)

components.notice(
    "These transformations simulate only a limited slice of real-world variation. This is an "
    "educational tool for this local demo model, not a security or adversarial-robustness "
    "benchmark, and it is not intended to bypass or evaluate any external system.",
    kind="info",
)

service = require_model()
uploaded = st.file_uploader(
    "Upload a digit image", type=["png", "jpg", "jpeg", "webp", "bmp"], key="robustness_upload"
)

transform_name = st.selectbox(
    "Transformation", list(TRANSFORMS.keys()), format_func=lambda k: k.replace("_", " ").title()
)
st.caption(TRANSFORM_DESCRIPTIONS.get(transform_name, ""))
severity = st.slider("Severity", 0.0, 1.0, 0.4, 0.05)

if uploaded is not None and service is not None:
    validation = validate_upload(uploaded.getvalue(), uploaded.name)
    if not validation.is_valid:
        for e in validation.errors:
            components.notice(e, kind="danger")
        st.stop()

    pre, original_pred = service.predict_from_gray_array(validation.gray)
    if pre.is_blank:
        components.notice("This image appears blank; nothing to transform.", kind="warning")
        st.stop()

    transform_fn = TRANSFORMS[transform_name]
    transformed = transform_fn(pre.model_input, severity, 42)

    from src.models.inference import predict_single

    transformed_pred = predict_single(
        service.loaded_model.model,
        transformed,
        temperature=service.temperature,
        model_version=service.model_version,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Original")
        components.image_preview(pre.model_input, f"Predicted: {original_pred.predicted_class}", width=180)
        components.metric_card("Confidence", f"{original_pred.calibrated_probability * 100:.1f}%")
    with col2:
        st.markdown("##### Transformed")
        components.image_preview(transformed, f"Predicted: {transformed_pred.predicted_class}", width=180)
        components.metric_card("Confidence", f"{transformed_pred.calibrated_probability * 100:.1f}%")

    changed = original_pred.predicted_class != transformed_pred.predicted_class
    delta = transformed_pred.calibrated_probability - original_pred.calibrated_probability
    if changed:
        components.notice(
            f"Prediction changed: {original_pred.predicted_class} -> {transformed_pred.predicted_class}. "
            f"Confidence change: {delta * 100:+.1f} points.",
            kind="danger",
        )
    else:
        components.notice(
            f"Prediction unchanged ({transformed_pred.predicted_class}). Confidence change: {delta * 100:+.1f} points.",
            kind="success" if delta >= -0.05 else "warning",
        )

    st.markdown("##### Robustness curve")
    if st.button("Generate curve across severities"):
        severities = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        accuracies = []
        preds_at_severity = []
        for s in severities:
            t_img = transform_fn(pre.model_input, s, 42)
            t_pred = predict_single(
                service.loaded_model.model,
                t_img,
                temperature=service.temperature,
                model_version=service.model_version,
            )
            preds_at_severity.append(t_pred.predicted_class)
            accuracies.append(1.0 if t_pred.predicted_class == original_pred.predicted_class else 0.0)

        fig = robustness_curve(severities, accuracies, transform_name.replace("_", " ").title())
        st.pyplot(fig)
        st.caption(
            "This curve shows whether the prediction stayed the same as the original "
            "(1 = unchanged, 0 = changed) as severity increases — a single-image illustration, "
            "not a population-level robustness score."
        )

        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(["severity", "predicted_class", "matches_original"])
        for s, p, a in zip(severities, preds_at_severity, accuracies, strict=False):
            writer.writerow([s, p, a])
        st.download_button(
            "Export curve (CSV)", csv_buf.getvalue(), "digitvision_robustness_curve.csv", "text/csv"
        )
else:
    components.empty_state("Upload a digit image above to begin robustness testing.")

with st.expander("Pre-computed robustness comparison (test-set sample)"):
    from src.utils.helpers import read_json
    from src.utils.paths import ROBUSTNESS_FILE

    if ROBUSTNESS_FILE.exists():
        rob = read_json(ROBUSTNESS_FILE)
        rows = [
            {
                "Model": k,
                "Mean accuracy across all transforms/severities": f"{v['mean_accuracy_across_all_transforms'] * 100:.1f}%",
            }
            for k, v in rob.items()
            if k != "_meta"
        ]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption(rob.get("_meta", {}).get("note", ""))
    else:
        st.caption("No pre-computed robustness comparison found.")

components.footer()
