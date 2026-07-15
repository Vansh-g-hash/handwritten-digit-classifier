"""Dataset Explorer — interactive exploration of the MNIST training data."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from src.ui import components
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme

apply_theme("Dataset Explorer", page_icon="📚")
render_sidebar()

components.hero("📚 Dataset Explorer", "An interactive look at the MNIST dataset this model was trained on.")


@st.cache_data(show_spinner="Loading MNIST (cached after first run)...")
def _load_splits_cached():
    try:
        from src.data.loader import load_mnist_splits

        return load_mnist_splits()
    except Exception:  # noqa: BLE001
        return None


splits = _load_splits_cached()
if splits is None:
    components.notice(
        "MNIST could not be loaded (likely no network access in this environment). "
        "Dataset exploration is unavailable offline, but the rest of the app is unaffected.",
        kind="warning",
    )
    st.stop()

st.markdown("#### Overview")
o1, o2, o3, o4 = st.columns(4)
with o1:
    components.metric_card("Training images", f"{len(splits.x_train):,}")
with o2:
    components.metric_card("Validation images", f"{len(splits.x_val):,}")
with o3:
    components.metric_card("Test images", f"{len(splits.x_test):,}")
with o4:
    components.metric_card("Classes", "10 (digits 0-9)")

st.markdown("#### Class distribution (training split)")
values, counts = np.unique(splits.y_train, return_counts=True)
st.bar_chart({str(v): int(c) for v, c in zip(values, counts, strict=False)})
st.caption("MNIST's classes are close to balanced but not perfectly equal.")

st.markdown("#### Sample grid")
rng = np.random.default_rng(0)
idx = rng.choice(len(splits.x_train), size=18, replace=False)
cols = st.columns(9)
for i, ix in enumerate(idx):
    with cols[i % 9]:
        components.image_preview(splits.x_train[ix][..., 0], f"Label {splits.y_train[ix]}", width=70)

st.markdown("#### Per-class browser")
digit = st.selectbox("Choose a digit to browse", list(range(10)))
digit_idx = np.where(splits.y_train == digit)[0][:12]
cols = st.columns(6)
for i, ix in enumerate(digit_idx):
    with cols[i % 6]:
        components.image_preview(splits.x_train[ix][..., 0], f"#{ix}", width=80)

st.markdown("#### Average digit image per class")
cols = st.columns(10)
for d in range(10):
    avg = splits.x_train[splits.y_train == d].mean(axis=0)[..., 0]
    with cols[d]:
        components.image_preview(avg, str(d), width=60)
st.caption(
    "The pixel-wise average of every training image in each class — shows the 'typical shape' MNIST learned from."
)

st.markdown("#### Pixel-intensity distribution")
sample = splits.x_train[idx].ravel()
fig_data = np.histogram(sample, bins=20, range=(0, 1))
st.bar_chart({f"{b:.2f}": int(c) for b, c in zip(fig_data[1][:-1], fig_data[0], strict=False)})
st.caption(
    "Distribution of normalized pixel intensities (0=black, 1=white) across a sample of training images. MNIST images are mostly black background with bright strokes."
)

st.markdown("#### Bounding-box size and centre-of-mass distribution")
sample_n = 300
sample_idx = rng.choice(len(splits.x_train), size=sample_n, replace=False)
box_sizes = []
coms = []
for ix in sample_idx:
    img = (splits.x_train[ix][..., 0] * 255).astype("uint8")
    ys, xs = np.where(img > 30)
    if len(xs) == 0:
        continue
    box_sizes.append(max(xs.max() - xs.min(), ys.max() - ys.min()))
    m = cv2.moments(img)
    if m["m00"] > 0:
        coms.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))

b1, b2 = st.columns(2)
with b1:
    st.markdown("**Bounding-box size (pixels)**")
    hist = np.histogram(box_sizes, bins=15)
    st.bar_chart({f"{int(b)}": int(c) for b, c in zip(hist[1][:-1], hist[0], strict=False)})
with b2:
    st.markdown("**Centre-of-mass scatter**")
    com_arr = np.array(coms)
    st.scatter_chart({"x": com_arr[:, 0], "y": com_arr[:, 1]})
st.caption(
    "Most MNIST digits are already reasonably centred and similarly sized — the canonical preprocessing pipeline replicates this normalization for arbitrary input images."
)

components.section_divider()
st.markdown("#### Dataset provenance and licensing")
st.markdown(
    "- **Source:** MNIST (Modified National Institute of Standards and Technology), assembled by "
    "Yann LeCun, Corinna Cortes, and Christopher Burges from NIST's original handwriting samples.\n"
    "- **Access:** loaded via `tensorflow.keras.datasets.mnist`, which downloads from a Google-hosted "
    "mirror and caches the file locally under `~/.keras/datasets`.\n"
    "- **License/attribution:** MNIST is made available for research and educational use; see "
    "`docs/DATA_CARD.md` for full attribution details.\n"
)

st.markdown("#### Known limitations and domain shift")
st.markdown(
    "- MNIST digits are pre-segmented, size-normalized, and centred — real-world input rarely "
    "arrives this clean.\n"
    "- The dataset does not represent all handwriting styles, ages, or motor-control profiles.\n"
    "- Domain shift is expected and significant between MNIST and: phone photos (lighting, "
    "perspective, JPEG artifacts), coloured backgrounds (this app converts to grayscale but color "
    "information is lost), marker drawings (thicker, less uniform strokes), stylus/touchscreen input "
    "(smoother strokes, different pressure dynamics), and low-resolution scans (blur, compression).\n"
    "- Do not assume MNIST-level accuracy transfers directly to any of the above without separate "
    "validation."
)

components.footer()
