"""Model Comparison — architectures actually trained and evaluated on the same test protocol."""

from __future__ import annotations

import json

import streamlit as st

from src.ui import components
from src.ui.charts import training_curves
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme
from src.utils.helpers import read_json
from src.utils.paths import COMPARISON_FILE, MODELS_DIR

apply_theme("Model Comparison", page_icon="⚖️")
render_sidebar()

components.hero(
    "⚖️ Model Comparison",
    "Every model below was actually trained and evaluated on the identical held-out MNIST test "
    "set — nothing here is fabricated or estimated.",
)

if not COMPARISON_FILE.exists():
    components.notice("No comparison data found. Run scripts/evaluate.py first.", kind="warning")
    st.stop()

comparison = read_json(COMPARISON_FILE)

st.markdown("#### Comparison table")
rows = []
for name, m in comparison.items():
    rows.append(
        {
            "Model": name,
            "Parameters": f"{m.get('param_count', 0):,}",
            "Test accuracy": f"{m.get('accuracy', 0) * 100:.2f}%",
            "Macro F1": f"{m.get('macro_f1', 0):.4f}",
            "Model size (KB)": f"{m.get('model_size_bytes', 0) / 1024:.0f}",
            "Single-image latency (ms)": f"{m.get('single_inference_ms', 0):.1f}",
            "Training time (s)": (
                f"{m.get('train_seconds_total', 0):.0f}" if m.get("train_seconds_total") else "—"
            ),
            "Augmentation": "Yes" if m.get("used_augmentation") else "No",
        }
    )
st.dataframe(rows, hide_index=True, use_container_width=True)
st.caption(
    "All models were evaluated once on the same 10,000-image MNIST test set, held out from "
    "training and validation for every run."
)

st.markdown("#### Architecture summaries")
for name, m in comparison.items():
    with st.expander(f"{name} — {m.get('description', '')}"):
        st.markdown(
            f"- Parameters: **{m.get('param_count', 0):,}**\n"
            f"- Test accuracy: **{m.get('accuracy', 0) * 100:.2f}%**, macro F1 **{m.get('macro_f1', 0):.4f}**\n"
            f"- Top-2 accuracy: **{m.get('top2_accuracy', 0) * 100:.2f}%**, "
            f"top-3 accuracy: **{m.get('top3_accuracy', 0) * 100:.2f}%**\n"
            f"- Best validation accuracy during training: "
            f"**{(m.get('best_val_accuracy') or 0) * 100:.2f}%** after {m.get('epochs_completed', '—')} epochs\n"
            f"- Trained with augmentation: **{'Yes' if m.get('used_augmentation') else 'No'}**"
        )
        history_path = MODELS_DIR / "_checkpoints" / name / "state.json"
        if history_path.exists():
            state = json.loads(history_path.read_text())
            hist = {
                "loss": state.get("loss_history", []),
                "val_loss": state.get("val_loss_history", []),
                "accuracy": state.get("accuracy_history", []),
                "val_accuracy": state.get("val_accuracy_history", []),
            }
            if hist["loss"]:
                st.pyplot(training_curves(hist, f"{name} training curves"))

components.section_divider()
st.markdown("#### Final model selection")
metadata_path = MODELS_DIR / "metadata.json"
if metadata_path.exists():
    metadata = read_json(metadata_path)
    components.notice(
        f"**Selected model: `{metadata.get('architecture')}`.** {metadata.get('selection_reason', '')}",
        kind="success",
    )
st.markdown(
    "**Selection criteria used:** accuracy, calibration quality, empirically-measured robustness "
    "under synthetic perturbations, inference latency, and architectural simplicity were weighed "
    "together — the largest or most heavily regularized model was not assumed to be the best. "
    "In this comparison, a smaller, more heavily regularized architecture (`improved_cnn`) actually "
    "underperformed the simpler original 2-convolution-layer architecture (`small_cnn`) on both "
    "clean test accuracy and this robustness battery within the training budget used here — a "
    "useful reminder that architectural sophistication does not automatically win."
)

components.footer()
