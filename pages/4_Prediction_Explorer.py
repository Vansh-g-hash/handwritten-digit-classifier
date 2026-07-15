"""Prediction Explorer — a deep dive into a single prediction's output."""

from __future__ import annotations

import streamlit as st

from src.data.validator import validate_upload
from src.ui import components
from src.ui.bootstrap import require_model
from src.ui.charts import class_probability_bar_chart, raw_vs_calibrated_chart
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme
from src.utils.helpers import read_json
from src.utils.paths import METRICS_FILE

apply_theme("Prediction Explorer", page_icon="🔬")
render_sidebar()

components.hero(
    "🔬 Prediction Explorer",
    "Upload a digit to see every number behind the prediction: raw vs. calibrated probability, "
    "margin, entropy, and which digits this one is most often confused with.",
)

service = require_model()
uploaded = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg", "webp", "bmp"])

if uploaded is not None and service is not None:
    validation = validate_upload(uploaded.getvalue(), uploaded.name)
    if not validation.is_valid:
        for e in validation.errors:
            components.notice(e, kind="danger")
        st.stop()

    pre, prediction = service.predict_from_gray_array(validation.gray)
    if pre.is_blank:
        components.notice("This image appears blank; nothing to explore.", kind="warning")
        st.stop()

    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.markdown("##### Model input (28x28)")
        components.image_preview(pre.model_input, "What the model actually sees", width=180)
        components.metric_card("Predicted class", prediction.predicted_class)
    with col_b:
        st.markdown("##### Core numbers")
        n1, n2, n3, n4 = st.columns(4)
        with n1:
            components.metric_card("Calibrated prob.", f"{prediction.calibrated_probability:.4f}")
        with n2:
            components.metric_card("Raw softmax prob.", f"{prediction.raw_probability:.4f}")
        with n3:
            components.metric_card(
                "Confidence margin", f"{prediction.uncertainty.margin:.4f}", "1st vs 2nd choice"
            )
        with n4:
            components.metric_card("Predictive entropy", f"{prediction.uncertainty.entropy:.4f}")

    components.notice(
        "Softmax confidence — raw or calibrated — reflects the model's internal certainty. "
        "It is not a guarantee of correctness, especially for unusual handwriting or inputs "
        "the model has never seen anything like.",
        kind="info",
    )
    if prediction.uncertainty.category != "confident":
        components.notice(
            f"Uncertainty category: {prediction.uncertainty.category.replace('_', ' ')}.", kind="warning"
        )
    if prediction.uncertainty.ood_status != "likely_in_distribution":
        components.notice(
            f"Out-of-distribution status: {prediction.uncertainty.ood_status.replace('_', ' ')}. "
            "This does not mean the input is definitely not a digit — see docs/LIMITATIONS.md.",
            kind="warning",
        )

    st.markdown("##### Top-k predictions")
    st.dataframe(
        [
            {
                "Rank": i + 1,
                "Digit": tk.class_name,
                "Calibrated": f"{tk.calibrated_probability:.4f}",
                "Raw": f"{tk.raw_probability:.4f}",
            }
            for i, tk in enumerate(prediction.top_k)
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("##### Class-probability distribution")
    st.pyplot(
        class_probability_bar_chart(
            [str(i) for i in range(10)],
            prediction.calibrated_probabilities,
            "Calibrated probability by class",
        )
    )

    st.markdown("##### Raw vs. calibrated probability")
    st.pyplot(
        raw_vs_calibrated_chart(
            [str(i) for i in range(10)], prediction.raw_probabilities, prediction.calibrated_probabilities
        )
    )
    st.caption(
        "Calibration (temperature scaling) adjusts raw softmax output so that confidence "
        "levels better match observed accuracy on held-out validation data — it does not "
        "change which class is predicted."
    )

    st.markdown("##### Similar / confusing digit pairs")
    if METRICS_FILE.exists():
        metrics = read_json(METRICS_FILE)
        pairs = metrics.get("most_confused_pairs", [])
        relevant = [
            p
            for p in pairs
            if str(p.get("true")) == prediction.predicted_class
            or str(p.get("predicted")) == prediction.predicted_class
        ]
        if relevant:
            st.dataframe(
                [
                    {
                        "True digit": p["true"],
                        "Predicted as": p["predicted"],
                        "Times confused (test set)": p["count"],
                    }
                    for p in relevant[:5]
                ],
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "These pairs are the digits most often confused with this class on the held-out test set — not assumptions."
            )
        else:
            st.caption("No notable confusion pairs recorded for this digit in the test-set evaluation.")
    else:
        st.caption("Run scripts/evaluate.py to populate confusion-pair data.")

    st.markdown("##### Input quality")
    diag = validation.diagnostics
    if diag:
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            components.metric_card("Resolution", f"{diag.width}x{diag.height}")
        with q2:
            components.metric_card("Contrast", f"{diag.contrast:.1f}")
        with q3:
            components.metric_card("Foreground ratio", f"{diag.foreground_ratio * 100:.1f}%")
        with q4:
            components.metric_card("Edge density", f"{diag.edge_density:.3f}")
else:
    components.empty_state("Upload a digit image above to explore its prediction in depth.")

components.footer()
