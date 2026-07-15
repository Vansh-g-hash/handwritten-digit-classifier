# Project Audit — DigitVision Lab (pre-rebuild)

**Date of audit:** 2026-07-14
**Auditor:** Claude, acting as senior CV/MLOps engineer
**Scope:** Full inspection of the repository as received (commit `d006aa7`, "Add files via upload") prior to the DigitVision Lab rebuild.

This document is a factual record of what the original project contained and what was wrong with it. It is intentionally blunt: the goal is to justify every rebuild decision that follows, not to flatter the starting point.

## 1. Inventory of the original repository

| File | Purpose | Verdict |
|---|---|---|
| `app.py` | Streamlit UI: single file upload, resize to 28×28, predict, bar chart | Works end-to-end for a clean, dark-digit-on-light-background PNG. Breaks or misleads for most other real-world inputs. |
| `model.py` | Training script: downloads MNIST, trains a 2-conv-layer CNN for 3 epochs, saves `digit_model.h5` | Trains successfully but has a hard correctness bug (see §3). |
| `digit_model.h5` | Trained weights, legacy Keras H5 format | Loads today, but H5 is a legacy format Keras is deprecating in favor of `.keras`; no version pinning means it can silently break on a newer TensorFlow. |
| `labels.pkl` | `joblib`-pickled `list(range(10))` | Unnecessary: it's just `[0..9]`. Pickle/joblib artifacts are also a supply-chain risk (arbitrary code execution on load) for something that carries zero information beyond a range. |
| `requirements.txt` | `streamlit`, `tensorflow`, `numpy`, `pillow`, `joblib` | No version pins at all — "works on my machine," not reproducible. `joblib` only exists to load `labels.pkl`. |
| `README.md` | ~15 lines, one-paragraph pitch, no usage/limitations/metrics | Marketing-free but also information-free. No accuracy numbers, no setup instructions beyond "pip install," no license section content, no limitations. |
| `LICENSE` | MIT | Fine, kept as-is. |

## 2. Model architecture (as found)

```
Conv2D(32, 3x3, relu) -> MaxPool(2x2) -> Conv2D(64, 3x3, relu) -> MaxPool(2x2)
-> Flatten -> Dense(128, relu) -> Dense(10, softmax)
```

- Input shape: `(28, 28, 1)`, float32, normalized to `[0, 1]` by dividing by 255.
- Output: 10-way softmax, one-hot (`categorical_crossentropy`).
- Optimizer: Adam, default learning rate, no schedule.
- Trained for a fixed 3 epochs, batch size 128. No early stopping, no checkpointing, no regularization (no dropout, no batch norm, no weight decay).
- No random seed set anywhere — every training run produces a different model with no way to reproduce a reported accuracy.

## 3. Critical correctness bug: test set used as validation set

```python
model.fit(x_train, y_train, epochs=3, batch_size=128, validation_data=(x_test, y_test))
```

`x_test`/`y_test` (MNIST's canonical 10,000-image test set) is passed directly as `validation_data`. This means:

- Every epoch's "validation accuracy" reported during training *is* test accuracy — there is no held-out set left to report a trustworthy final number.
- If anyone had added early stopping or model selection on `val_accuracy` (a natural next step), it would have been implicitly tuning on the test set — a textbook train/test leakage bug.
- There is no separate validation split at all; MNIST's 60,000 training images are used entirely for gradient updates.

**Rebuild fix:** stratified 90/10 split of the 60,000 training images into train/validation; the 10,000-image test set is touched exactly once, at the end, for final reporting.

## 4. Preprocessing audit

| Question | Finding |
|---|---|
| Colour inversion handled? | **No.** Images are only grayscale-converted (`.convert("L")`). MNIST digits are white-on-black; a normal photo of pencil-on-paper (dark-on-light) is fed to the model exactly inverted, with no detection or correction. This alone likely explains most real-world misclassifications. |
| Centring handled? | **No.** No bounding-box crop, no centre-of-mass alignment. A digit drawn small in a corner of the uploaded image is resized as-is. |
| Aspect ratio preserved? | **No.** `image.resize((28, 28))` blindly stretches whatever the input aspect ratio is to a square, distorting digit proportions. |
| Blank/near-blank images rejected? | **No.** A blank image is happily resized, normalized, and run through the model, which will emit some confident-looking softmax output for nothing. |
| Confidence calibrated? | **No.** Raw softmax max is displayed as a percentage with no calibration, no temperature scaling, no indication that softmax "confidence" is not the same as correctness probability. |
| EXIF orientation corrected? | **No.** |
| Alpha/transparency handled? | **No.** An RGBA PNG with transparency is converted via `.convert("L")`, which composites transparent pixels as black in Pillow's default behavior — silently corrupting the image content. |
| Upload size/type limits? | **No.** `type=["png","jpg","jpeg"]` is the only guard; no size cap, no corrupt-file handling (a truncated file will raise an unhandled `PIL.UnidentifiedImageError` and crash the app with a raw traceback). |

## 5. Engineering / MLOps audit

- **Reproducibility:** no seed, no pinned dependency versions, no recorded TensorFlow/Python version, no dataset fingerprint. Two people running `model.py` today will get two different `digit_model.h5` files with two different (undocumented) accuracies.
- **Artifact trust & format:** `digit_model.h5` (legacy HDF5 Keras format) and `labels.pkl` (pickle via joblib). Loading a `.h5`/pickle file from an untrusted source can execute arbitrary code; the app itself is fine since these are first-party artifacts, but the pattern is worth retiring in favor of the modern `.keras` format + plain JSON for labels, which is both safer and future-proof.
- **Paths:** `"digit_model.h5"` and `"labels.pkl"` are bare relative filenames, resolved against whatever the current working directory happens to be when Streamlit is launched. This breaks the moment the app is launched from a different directory (common with Streamlit Cloud, Docker, or `streamlit run subdir/app.py`).
- **Error handling:** none. Any exception (bad file, missing model, TensorFlow import failure) propagates as a raw Streamlit traceback — no user-facing message, and no logging.
- **Testing:** zero tests of any kind.
- **Evaluation:** no evaluation artifact exists beyond whatever printed to stdout during the one training run someone did locally; no confusion matrix, no per-class metrics, no error analysis.
- **Language around accuracy:** the README and app do not currently make false "human-level"/"production-ready" claims, which is good — but they also give the user no way to know the real test accuracy, so the omission reads as untested rather than modest.
- **Deployment:** would technically boot on Streamlit Community Cloud (the dependency list is short), but the unpinned `tensorflow` requirement risks pulling in a version incompatible with the H5 file's saved format in the future, and there is no `.streamlit/config.toml`, no health check, no resource-conscious model loading (`@st.cache_resource` is not used — the model reloads from disk on every rerun).
- **Accessibility:** default Streamlit styling, one `st.title`/`st.write`, an unlabelled bar chart (`st.bar_chart(prediction[0])`) with no axis labels, no digit labels on the x-axis, and colour is the only signal distinguishing bars.

## 6. What was worth keeping

- The core idea (Conv→Pool→Conv→Pool→Dense CNN on MNIST) is a reasonable, appropriately-sized architecture for 28×28 digits — it was kept as the *baseline* CNN in the new architecture comparison, not thrown away.
- MIT license — kept unchanged.
- Streamlit as the framework — kept and expanded into a proper multi-page app, per the project's own technology constraints.
- The general idea of "upload → preprocess → predict → show confidence" is exactly right as a product loop; it just needed every step re-engineered.

## 7. Rebuild priorities this audit drove

1. Fix the train/val/test leakage bug before anything else — no metric from the old pipeline can be trusted or reused.
2. Build a real preprocessing pipeline: grayscale → inversion detection → threshold → bounding-box crop → aspect-ratio-preserving resize → centre-of-mass centring → optional deskew → normalize.
3. Replace H5 + pickle with `.keras` + JSON, with metadata/checksum validation at load time.
4. Add calibration (temperature scaling) and uncertainty metrics (entropy, margin) so displayed confidence is honest.
5. Add OOD heuristics so blank/noise/non-digit inputs get flagged instead of confidently misclassified.
6. Add explainability (Grad-CAM/saliency) so "why did the model choose this" has a real answer.
7. Add tests, logging, typed config, and documentation — none of which existed.
8. Centralize paths (`pathlib`, resolved from the package root) so the app runs correctly regardless of the current working directory.

Everything below this document in the repository is the result of acting on these findings.
