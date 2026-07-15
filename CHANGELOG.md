# Changelog

## [1.0.0] -- 2026-07-15 -- DigitVision Lab rebuild

Complete rebuild of the original single-file "Handwritten Digit
Classifier" into DigitVision Lab, a multi-page computer-vision platform.
See `docs/PROJECT_AUDIT.md` for the full audit of the original code that
motivated every change below.

### Fixed

- **Train/test leakage:** the original training script passed the MNIST
  test set directly as `validation_data`, meaning no metric it ever
  reported was a trustworthy, held-out number. Replaced with a stratified
  90/10 train/validation split of the training data only; the test set is
  now touched exactly once, in `scripts/evaluate.py`.
- **No inversion/centering/aspect-ratio handling:** the original
  preprocessing was a single blind `resize((28, 28))`. Replaced with an
  8-stage pipeline (grayscale -> inversion detection -> Otsu threshold ->
  bounding-box crop -> aspect-ratio-preserving resize -> centre-of-mass
  centering -> optional deskew -> normalize).
- **Transparency composited onto black:** RGBA uploads now composite onto
  white before grayscale conversion, not black.
- **Unpinned dependencies:** `requirements.txt` now pins every runtime
  dependency to the exact version this project was built and tested
  against.
- **Legacy H5 + pickle artifacts:** replaced with the modern `.keras`
  format plus plain JSON metadata/class-names, with SHA-256 checksum
  validation at load time. `digit_model.h5` and `labels.pkl` are retained
  on disk for now but gitignored and documented for local removal (see
  README, "Migrating from the old layout").
- **Bare relative file paths:** replaced with `src/utils/paths.py`,
  resolved from the package root, so the app behaves identically
  regardless of the working directory it's launched from.
- **No error handling:** raw Pillow/TensorFlow exceptions no longer
  propagate to the user as tracebacks; every entry point (UI, API, CLI)
  now surfaces a clear, user-facing message.

### Added

- Streamlit multi-page app (11 pages): Draw Digit, Upload Image, Batch
  Recognition, Prediction Explorer, Explainability, Robustness Lab, Error
  Analysis, Dataset Explorer, Model Comparison, Model Monitoring, About.
- Three compared architectures (`baseline_dense`, `small_cnn`,
  `improved_cnn`) trained and evaluated on the identical held-out test
  set; `small_cnn` selected on measured accuracy and robustness (see
  `docs/MODEL_CARD.md`).
- Calibration (temperature scaling), uncertainty/OOD heuristics
  (entropy, margin, calibrated confidence).
- Explainability: Grad-CAM, vanilla saliency, integrated gradients,
  occlusion sensitivity.
- Robustness Lab: interactive single-image perturbation testing plus a
  reproducible 13-transform x 3-severity population battery
  (`scripts/robustness_battery.py`).
- FastAPI service (`api/main.py`) with health, model-info, predict,
  predict-batch, and explain endpoints.
- CLI (`cli/predict.py`) for single-file or directory batch prediction.
- PDF and JSON/CSV reporting (single prediction and batch summaries).
- Security hardening: ZIP-slip prevention, archive-bomb guards, CSV
  formula-injection sanitization, upload size/type limits, decompression-bomb
  guard.
- 129 pytest tests across 14 files, 74% overall coverage.
- CI (GitHub Actions): ruff, black, mypy, pytest+coverage, app/API import
  and artifact-validation smoke tests, on Python 3.11 and 3.12.
- Docker + Compose, Makefile, `pyproject.toml`-based tool configuration.
- Full documentation set: `docs/PROJECT_AUDIT.md`, `ARCHITECTURE.md`,
  `MODEL_CARD.md`, `DATA_CARD.md`, `PREPROCESSING.md`,
  `EXPLAINABILITY.md`, `LIMITATIONS.md`, `SECURITY.md`, `DEPLOYMENT.md`.

### Changed

- `README.md` fully rewritten to describe the actual, current
  functionality, tech stack, real measured metrics, and honest
  limitations (previously ~15 lines with no metrics or limitations).

## [0.1.0] -- original project (pre-rebuild)

Single-file Streamlit app + training script. See `docs/PROJECT_AUDIT.md`
for a full accounting of what it did and did not do.
