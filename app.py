"""DigitVision Lab — Home Dashboard.

Entry point for the Streamlit multi-page app. Business logic (model
loading, evaluation, metadata) lives in ``src/``; this file is presentation
and orchestration only, as required by the project's Streamlit engineering
guidelines.
"""

from __future__ import annotations

import streamlit as st

from src.constants import APP_NAME, APP_TAGLINE
from src.ui import components, content
from src.ui.bootstrap import require_model
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme
from src.utils.helpers import read_json
from src.utils.paths import CALIBRATION_FILE, COMPARISON_FILE, METADATA_FILE, MODEL_FILE

apply_theme("Home", page_icon="🔷")

metadata: dict = {}
if METADATA_FILE.exists():
    metadata = read_json(METADATA_FILE)

render_sidebar(
    model_version=metadata.get("model_version"),
    test_accuracy=metadata.get("test_accuracy"),
)

components.hero(
    f"🔷 {APP_NAME}",
    APP_TAGLINE,
    "Draw, upload, or batch-process handwritten digits and see exactly how a "
    "convolutional neural network sees them — including what it's unsure about.",
)

st.markdown("#### Get started")
col1, col2, col3 = st.columns(3)
with col1:
    st.page_link("pages/1_Draw_Digit.py", label="✏️  Draw a digit", use_container_width=True)
with col2:
    st.page_link("pages/2_Upload_Image.py", label="🖼️  Upload an image", use_container_width=True)
with col3:
    st.page_link("pages/3_Batch_Recognition.py", label="🗂️  Analyze a batch", use_container_width=True)

components.section_divider()

st.markdown("#### What this platform demonstrates")
feature_cols = st.columns(3)
features = [
    (
        "⚡",
        "Real-time CNN inference",
        "A small, purpose-built convolutional network classifies each digit in well under a second on CPU.",
    ),
    (
        "🧪",
        "Rigorous preprocessing",
        "Grayscale conversion, automatic inversion detection, bounding-box cropping, and centre-of-mass centring — not a blind resize.",
    ),
    (
        "📊",
        "Honest confidence analysis",
        "Calibrated probabilities, predictive entropy, and confidence margins — softmax is never treated as ground truth.",
    ),
    (
        "🔍",
        "Explainable AI",
        "Grad-CAM, saliency maps, and integrated gradients show which pixels drove each prediction.",
    ),
    (
        "🛡️",
        "Robustness testing",
        "Interactive, deterministic perturbation tests (noise, blur, rotation, occlusion, and more) with measurable accuracy curves.",
    ),
    (
        "🔬",
        "Model transparency",
        "Every metric on this page is loaded from generated evaluation artifacts — nothing here is hardcoded.",
    ),
]
for i, (icon, title, body) in enumerate(features):
    with feature_cols[i % 3]:
        components.card(title, body, icon=icon)
        st.write("")

components.section_divider()

st.markdown("#### How it works")
how_cols = st.columns(4)
steps = [
    ("1", "Capture input", "Draw with your mouse/touch, upload an image, or submit a batch."),
    (
        "2",
        "Normalize",
        "Automatic grayscale, inversion correction, cropping, and centring into a 28x28 frame.",
    ),
    ("3", "Run inference", "A CNN trained on MNIST produces class probabilities in milliseconds."),
    (
        "4",
        "Inspect results",
        "Review calibrated confidence, uncertainty, and an explanation of the decision.",
    ),
]
for i, (num, title, body) in enumerate(steps):
    with how_cols[i]:
        components.card(f"{num}. {title}", body)

components.section_divider()

st.markdown("#### Current model snapshot")
if metadata:
    m_cols = st.columns(4)
    with m_cols[0]:
        components.metric_card("Model version", str(metadata.get("model_version", "—")))
        components.metric_card("Architecture", str(metadata.get("architecture", "—")))
    with m_cols[1]:
        components.metric_card("Training date", str(metadata.get("training_date", "—")))
        components.metric_card("Test accuracy", f"{metadata.get('test_accuracy', 0) * 100:.2f}%")
    with m_cols[2]:
        ece = None
        if CALIBRATION_FILE.exists():
            ece = read_json(CALIBRATION_FILE).get("ece_after")
        components.metric_card("Calibration error (ECE)", f"{ece:.4f}" if ece is not None else "—")
        size_kb = (metadata.get("model_size_bytes") or 0) / 1024
        components.metric_card("Model size", f"{size_kb:.0f} KB")
    with m_cols[3]:
        comparison = read_json(COMPARISON_FILE) if COMPARISON_FILE.exists() else {}
        own = comparison.get(metadata.get("architecture", ""), {})
        latency = own.get("single_inference_ms")
        components.metric_card(
            "Inference latency",
            f"{latency:.1f} ms" if latency else "—",
            "Single image, this environment; see docs/MODEL_CARD.md",
        )
        components.metric_card("Parameters", f"{metadata.get('parameter_count', 0):,}")

    st.caption(
        f"Benchmark environment: {metadata.get('benchmark_environment', 'unspecified')}. "
        "Latency is not hardware-independent and will vary on other machines."
    )
    st.caption(
        "Dataset: MNIST — 60,000 training images (split into train/validation) and "
        "10,000 held-out test images. See the Dataset Explorer page for details."
    )
else:
    components.notice(
        "No trained model artifacts were found yet. Run `python scripts/train.py`, "
        "`scripts/evaluate.py`, `scripts/calibrate.py`, and `scripts/export_model.py` "
        "to generate them.",
        kind="warning",
    )

components.section_divider()

st.markdown("#### Limitations")
for bullet in content.LIMITATIONS_BULLETS:
    st.markdown(f"- {bullet}")

components.notice(content.PRIVACY_STATEMENT, kind="info")

st.markdown(
    "See `docs/MODEL_CARD.md` and `docs/DATA_CARD.md` in the repository for full "
    "model and dataset documentation, or visit the About page."
)

components.footer(metadata.get("model_version"))

# Keep the model warm for the rest of the session (also validates artifacts early).
if MODEL_FILE.exists():
    require_model()
