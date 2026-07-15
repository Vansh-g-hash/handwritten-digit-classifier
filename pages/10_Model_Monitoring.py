"""Model Monitoring — offline, educational drift analysis for a user-supplied batch.

This is explicitly NOT a live production monitoring dashboard: there is no real
traffic, no persisted history, and no invented users. It is a one-shot,
offline comparison of a batch you upload right now against reference
statistics from MNIST.
"""

from __future__ import annotations

import streamlit as st

from src.data.validator import validate_upload
from src.services.batch_service import process_batch_files
from src.services.monitoring_service import compute_drift_report
from src.ui import components
from src.ui.bootstrap import require_model
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme

apply_theme("Model Monitoring", page_icon="📡")
render_sidebar()

components.hero(
    "📡 Model Monitoring (Offline)",
    "Upload a batch of images to see simple drift indicators compared against reference "
    "statistics — an educational tool, not a live production dashboard.",
)
components.notice(
    "This page shows offline analysis of a batch you upload right now. There is no real "
    "traffic, no persisted user history, and uploaded images are not retained after processing.",
    kind="info",
)

service = require_model()
files = st.file_uploader(
    "Upload a batch of digit images", type=["png", "jpg", "jpeg", "webp", "bmp"], accept_multiple_files=True
)

if files and service is not None:
    if st.button("Analyze batch", type="primary"):
        with st.spinner("Processing batch and computing drift indicators..."):
            summary = process_batch_files(service, [(f.name, f.getvalue()) for f in files])

            diagnostics = []
            uncertainty_cats = []
            ood_statuses = []
            for f in files:
                v = validate_upload(f.getvalue(), f.name)
                if v.is_valid and v.diagnostics:
                    diagnostics.append(v.diagnostics)
            for item in summary.items:
                if item.ok:
                    uncertainty_cats.append(item.uncertainty_category)
                    ood_statuses.append(item.ood_status)

            report = compute_drift_report(summary, diagnostics, uncertainty_cats, ood_statuses)

        if report.sample_size_warning:
            components.notice(report.sample_size_warning, kind="warning")

        st.markdown("#### Drift indicators")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            components.metric_card(
                "Mean foreground ratio",
                f"{report.mean_foreground_ratio * 100:.1f}%",
                "Reference: roughly 10-25% for MNIST-style digits",
            )
        with d2:
            components.metric_card("Mean contrast", f"{report.mean_contrast:.1f}")
        with d3:
            components.metric_card(
                "OOD rate",
                f"{report.ood_rate * 100:.1f}%",
                "Fraction flagged as possibly out-of-distribution",
            )
        with d4:
            components.metric_card(
                "Preprocessing failure rate", f"{report.preprocessing_failure_rate * 100:.1f}%"
            )

        st.markdown("##### Predicted-class distribution")
        if report.predicted_class_distribution:
            st.bar_chart(report.predicted_class_distribution)

        st.markdown("##### Uncertainty distribution")
        if report.uncertainty_distribution:
            st.bar_chart(report.uncertainty_distribution)

        st.markdown("##### What each metric means")
        st.markdown(
            "- **Foreground ratio**: fraction of pixels detected as digit stroke vs. background. "
            "Very high or very low values compared to typical MNIST digits may indicate noisy, "
            "faint, or unusual input.\n"
            "- **OOD rate**: fraction of the batch flagged by the model's out-of-distribution "
            "heuristics — a rising rate over time could indicate the incoming data no longer "
            "resembles MNIST-style digits.\n"
            "- **Preprocessing failure rate**: fraction of files that failed validation entirely "
            "(corrupted, unsupported, or blank) — a rising rate often indicates an upstream data "
            "quality issue rather than a model problem."
        )

        if report.notes:
            st.markdown("##### Notes")
            for note in report.notes:
                components.notice(note, kind="info")

        import json

        report_json = json.dumps(report.to_dict(), indent=2)
        st.download_button(
            "Download monitoring report (JSON)",
            report_json,
            "digitvision_monitoring_report.json",
            "application/json",
        )
else:
    components.empty_state("Upload a batch of images above and click Analyze to see drift indicators.")

components.footer()
