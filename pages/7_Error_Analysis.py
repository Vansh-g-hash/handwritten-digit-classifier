"""Error Analysis — confusion matrix and misclassification browser on the test set."""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.ui import components
from src.ui.bootstrap import require_model
from src.ui.charts import confusion_matrix_heatmap
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme
from src.utils.helpers import read_json
from src.utils.paths import METRICS_FILE

apply_theme("Error Analysis", page_icon="📉")
render_sidebar()

components.hero(
    "📉 Error Analysis",
    "Explore the deployed model's confusion matrix and browse real misclassified test-set examples.",
)

if not METRICS_FILE.exists():
    components.notice("No evaluation metrics found. Run scripts/evaluate.py first.", kind="warning")
    st.stop()

metrics = read_json(METRICS_FILE)
class_names = [str(i) for i in range(10)]

tab1, tab2 = st.tabs(["Confusion matrix", "Misclassification browser"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(
            confusion_matrix_heatmap(
                metrics["confusion"], class_names, normalized=False, title="Confusion matrix (counts)"
            )
        )
        st.caption("Rows = true digit, columns = predicted digit. Diagonal = correct predictions.")
    with c2:
        st.pyplot(
            confusion_matrix_heatmap(
                metrics["confusion_normalized"],
                class_names,
                normalized=True,
                title="Confusion matrix (row-normalized)",
            )
        )
        st.caption(
            "Each row sums to 1.0, showing what fraction of each true digit was predicted as each class."
        )

    st.markdown("##### Most confused pairs (test set)")
    pairs = metrics.get("most_confused_pairs", [])
    if pairs:
        st.dataframe(
            [{"True digit": p["true"], "Predicted as": p["predicted"], "Count": p["count"]} for p in pairs],
            hide_index=True,
            use_container_width=True,
        )
        top = pairs[0]
        st.markdown(
            f"**Plain-language conclusion:** the most common confusion on the test set is true "
            f"digit **{top['true']}** predicted as **{top['predicted']}** ({top['count']} times). "
            "This is computed directly from the evaluation pipeline, not assumed."
        )
    else:
        components.notice(
            "No misclassifications recorded — unexpected for a real test set; check evaluation output.",
            kind="info",
        )

with tab2:
    service = require_model()
    if service is None:
        st.stop()

    @st.cache_data(show_spinner="Loading test set and running inference...")
    def _load_test_errors():
        from src.data.loader import load_mnist_splits

        splits = load_mnist_splits()
        probs = service.loaded_model.model.predict(splits.x_test, verbose=0)
        preds = probs.argmax(axis=1)
        return splits.x_test, splits.y_test, preds, probs

    x_test, y_test, preds, probs = _load_test_errors()
    wrong_mask = preds != y_test

    f1, f2, f3 = st.columns(3)
    with f1:
        true_filter = st.selectbox("True digit", ["All"] + class_names)
    with f2:
        pred_filter = st.selectbox("Predicted digit", ["All"] + class_names)
    with f3:
        conf_range = st.slider("Confidence range", 0.0, 1.0, (0.0, 1.0))

    mask = wrong_mask.copy()
    if true_filter != "All":
        mask &= y_test == int(true_filter)
    if pred_filter != "All":
        mask &= preds == int(pred_filter)
    confidences = probs.max(axis=1)
    mask &= (confidences >= conf_range[0]) & (confidences <= conf_range[1])

    indices = np.where(mask)[0]
    st.markdown(f"##### {len(indices)} misclassified example(s) match these filters")

    show_n = min(24, len(indices))
    if show_n > 0:
        cols = st.columns(6)
        for i, idx in enumerate(indices[:show_n]):
            with cols[i % 6]:
                components.image_preview(
                    x_test[idx][..., 0],
                    f"True {y_test[idx]} / Pred {preds[idx]} ({confidences[idx] * 100:.0f}%)",
                    width=90,
                )
    else:
        components.empty_state("No misclassified examples match these filters.")

    st.markdown("##### High-confidence incorrect examples")
    high_conf_wrong = np.where(wrong_mask & (confidences > 0.9))[0]
    st.caption(
        f"{len(high_conf_wrong)} example(s) where the model was >90% confident but wrong — "
        "these are the most instructive errors to inspect."
    )
    if len(high_conf_wrong) > 0:
        cols = st.columns(6)
        for i, idx in enumerate(high_conf_wrong[:6]):
            with cols[i]:
                components.image_preview(
                    x_test[idx][..., 0], f"True {y_test[idx]} / Pred {preds[idx]}", width=90
                )

    st.markdown("##### Low-confidence correct examples")
    correct_mask = ~wrong_mask
    low_conf_correct = np.where(correct_mask & (confidences < 0.6))[0]
    st.caption(f"{len(low_conf_correct)} example(s) the model got right despite low confidence.")
    if len(low_conf_correct) > 0:
        cols = st.columns(6)
        for i, idx in enumerate(low_conf_correct[:6]):
            with cols[i]:
                components.image_preview(
                    x_test[idx][..., 0], f"Pred {preds[idx]} ({confidences[idx] * 100:.0f}%)", width=90
                )

components.footer()
