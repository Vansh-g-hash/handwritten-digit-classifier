"""Batch Recognition — process many images or a ZIP archive at once."""

from __future__ import annotations

import streamlit as st

from src.config import CONFIG
from src.services.batch_service import process_batch_files, process_zip_upload
from src.services.export_service import batch_summary_to_csv, batch_summary_to_json
from src.services.report_service import build_batch_report
from src.ui import components
from src.ui.bootstrap import require_model
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme

apply_theme("Batch Recognition", page_icon="🗂️")
render_sidebar()

components.hero(
    "🗂️ Batch Recognition",
    f"Upload up to {CONFIG.upload.max_batch_files} individual images, or a single ZIP archive "
    f"(max {CONFIG.upload.max_zip_bytes / 1e6:.0f} MB), for controlled batch processing.",
)

service = require_model()

mode = st.radio("Input mode", ["Multiple images", "ZIP archive"], horizontal=True)

summary = None
if mode == "Multiple images":
    files = st.file_uploader(
        "Choose images",
        type=[ext.lstrip(".") for ext in CONFIG.upload.allowed_extensions],
        accept_multiple_files=True,
    )
    if files:
        st.caption(f"{len(files)} file(s) selected.")
        if st.button("Process batch", type="primary"):
            with st.spinner("Processing batch..."):
                summary = process_batch_files(service, [(f.name, f.getvalue()) for f in files])
else:
    zip_file = st.file_uploader("Choose a ZIP archive", type=["zip"])
    if zip_file:
        if st.button("Process ZIP", type="primary"):
            with st.spinner("Safely extracting and processing archive..."):
                summary = process_zip_upload(service, zip_file.getvalue())

if summary is not None:
    if summary.rejected_files:
        for msg in summary.rejected_files[:15]:
            components.notice(msg, kind="warning")

    st.markdown("#### Summary")
    s_cols = st.columns(4)
    with s_cols[0]:
        components.metric_card("Files processed", str(summary.files_processed))
    with s_cols[1]:
        components.metric_card("Successful", str(summary.successful))
    with s_cols[2]:
        components.metric_card("Failed", str(summary.failed))
    with s_cols[3]:
        components.metric_card("Low-confidence", str(summary.low_confidence_count))

    if summary.class_distribution:
        st.markdown("##### Predicted class distribution")
        st.bar_chart(summary.class_distribution)
        st.caption("Count of each predicted digit across the batch.")

    st.markdown("#### Filters")
    f_cols = st.columns(3)
    with f_cols[0]:
        class_filter = st.multiselect("Predicted class", [str(i) for i in range(10)])
    with f_cols[1]:
        min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
    with f_cols[2]:
        status_filter = st.selectbox("Status", ["All", "Valid only", "Invalid only"])

    filtered = summary.items
    if class_filter:
        filtered = [i for i in filtered if i.predicted_class in class_filter]
    if min_conf > 0:
        filtered = [i for i in filtered if (i.top_confidence or 0) >= min_conf]
    if status_filter == "Valid only":
        filtered = [i for i in filtered if i.ok]
    elif status_filter == "Invalid only":
        filtered = [i for i in filtered if not i.ok]

    st.markdown(f"#### Results ({len(filtered)} of {len(summary.items)})")
    table_rows = [
        {
            "File": item.display_name,
            "Status": "✅ OK" if item.ok else "❌ Failed",
            "Predicted": item.predicted_class or "—",
            "Confidence": f"{item.top_confidence * 100:.1f}%" if item.top_confidence is not None else "—",
            "2nd guess": item.second_class or "—",
            "Uncertainty": item.uncertainty_category or "—",
            "OOD status": item.ood_status or "—",
            "Error": item.error or "",
        }
        for item in filtered
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.markdown("#### Downloads")
    dl_cols = st.columns(4)
    with dl_cols[0]:
        st.download_button("Full CSV", batch_summary_to_csv(summary), "digitvision_batch.csv", "text/csv")
    with dl_cols[1]:
        st.download_button(
            "Full JSON", batch_summary_to_json(summary), "digitvision_batch.json", "application/json"
        )
    with dl_cols[2]:
        model_version = service.model_version if service else "unknown"
        pdf_bytes = build_batch_report(summary, model_version)
        st.download_button("PDF summary", pdf_bytes, "digitvision_batch_report.pdf", "application/pdf")
    with dl_cols[3]:
        low_conf_names = "\n".join(
            item.display_name for item in summary.items if item.uncertainty_category == "low_confidence"
        )
        st.download_button(
            "Low-confidence filenames (TXT)",
            low_conf_names or "None",
            "digitvision_low_confidence.txt",
            "text/plain",
        )
else:
    components.empty_state("Select files or a ZIP archive above, then click Process to begin.")

components.section_divider()
st.markdown("### 🧪 Experimental: Multi-digit sequence recognition")
components.notice(
    "Experimental feature. This uses classical computer-vision segmentation (connected "
    "components), not a trained detector. Touching or overlapping digits will likely segment "
    "incorrectly, and this does not claim OCR-level reliability.",
    kind="warning",
)
seq_file = st.file_uploader(
    "Upload an image containing multiple digits", type=["png", "jpg", "jpeg"], key="multi_digit"
)
min_area = st.slider("Minimum component size (pixels)", 10, 200, 40, key="min_component_area")

if seq_file is not None and service is not None:
    from src.data.preprocessing import preprocess_digit
    from src.data.segmentation import segment_digits
    from src.data.validator import validate_upload

    validation = validate_upload(seq_file.getvalue(), seq_file.name)
    if not validation.is_valid:
        for e in validation.errors:
            components.notice(e, kind="danger")
    else:
        segments = segment_digits(validation.gray, min_component_area=min_area)
        if not segments:
            components.notice(
                "No candidate digit regions were detected. Try lowering the minimum component size.",
                kind="warning",
            )
        else:
            st.caption(f"Detected {len(segments)} candidate region(s), ordered left to right.")
            excluded = st.multiselect(
                "Exclude false detections (by position, left to right)",
                list(range(len(segments))),
                format_func=lambda i: f"Region {i + 1}",
            )
            sequence = []
            cols = st.columns(min(len(segments), 8))
            for i, seg in enumerate(segments):
                if i in excluded:
                    continue
                pre = preprocess_digit(seg.crop, deskew=True)
                if pre.is_blank:
                    continue
                _, pred = None, None
                from src.models.inference import predict_single

                pred = predict_single(
                    service.loaded_model.model,
                    pre.model_input,
                    temperature=service.temperature,
                    model_version=service.model_version,
                )
                sequence.append(pred.predicted_class)
                with cols[i % len(cols)]:
                    components.image_preview(seg.crop, f"Region {i + 1}: {pred.predicted_class}", width=80)
            if sequence:
                st.markdown(f"##### Reconstructed sequence: `{''.join(sequence)}`")
                st.caption(
                    "Read left to right from the included regions above. Verify against the source image before trusting this output."
                )

components.footer()
