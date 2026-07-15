# Architecture

DigitVision Lab is organized into clearly separated layers so that the
Streamlit UI, the FastAPI service, and the CLI all share exactly one
implementation of preprocessing, inference, calibration, and explainability
-- never three copies of the same logic drifting apart.

## Layers

```mermaid
flowchart TB
    subgraph Entry points
        UI[Streamlit app.py + pages/]
        API[FastAPI api/main.py]
        CLI[cli/predict.py]
    end

    subgraph Services (src/services)
        PS[prediction_service.py]
        BS[batch_service.py]
        ES[export_service.py]
        RS[report_service.py]
        MS[monitoring_service.py]
    end

    subgraph Core (src/models, src/data)
        REG[models/registry.py]
        INF[models/inference.py]
        CAL[models/calibration.py]
        UNC[models/uncertainty.py]
        XAI[models/explainability.py]
        ROB[models/robustness.py]
        PRE[data/preprocessing.py]
        LOAD[data/loader.py]
        AUG[data/augmentation.py]
        ARCH[models/architectures.py]
    end

    subgraph Artifacts (models/)
        MODEL[digitvision.keras + .tflite]
        META[metadata.json]
        METRICS[metrics.json]
        CALIBFILE[calibration.json]
        COMP[comparison.json]
        ROBFILE[robustness.json]
    end

    UI --> PS
    UI --> BS
    API --> PS
    API --> BS
    CLI --> PS

    PS --> PRE
    PS --> REG
    PS --> INF
    PS --> UNC
    BS --> PS
    BS --> ES
    RS --> PS

    REG --> MODEL
    REG --> META
    REG --> METRICS
    REG --> CALIBFILE
    INF --> CAL

    ARCH --> LOAD
    ARCH --> AUG
```

## Directory layout

```
app.py                  Streamlit home page (dashboard)
pages/                  11 Streamlit pages (Draw, Upload, Batch, Explorer,
                        Explainability, Robustness, Error Analysis, Dataset
                        Explorer, Model Comparison, Monitoring, About)
api/main.py             FastAPI service (health, model-info, predict,
                        predict-batch, explain)
cli/predict.py          Command-line batch predictor

src/
  config.py             Typed, env-overridable configuration (single source
                        of truth -- see .env.example)
  constants.py           Fixed constants (app name, class names, image size)
  schemas.py              Pydantic-style response/request dataclasses
  data/
    loader.py            MNIST loading + stratified train/val/test split
                        (the direct fix for the leakage bug in
                        docs/PROJECT_AUDIT.md)
    preprocessing.py      Canonical digit preprocessing pipeline (see
                        docs/PREPROCESSING.md)
    augmentation.py       Label-preserving training-time augmentation
    segmentation.py       Classical CV multi-digit segmentation (experimental)
    validator.py          Upload validation (size, format, decode safety)
    synthetic.py          Synthetic non-digit samples used for uncertainty
                        testing
  models/
    architectures.py      Three compared architectures (baseline_dense,
                        small_cnn, improved_cnn)
    training.py            Reusable train_model() used by scripts/train.py
                        and the training smoke test
    evaluation.py          Metrics computation (accuracy, F1, confusion,
                        top-k, latency)
    calibration.py         Temperature scaling, ECE/Brier/NLL
    uncertainty.py         Entropy/margin/OOD heuristics (never a certainty
                        claim -- see docs/LIMITATIONS.md)
    explainability.py      Grad-CAM, saliency, integrated gradients,
                        occlusion sensitivity (docs/EXPLAINABILITY.md)
    robustness.py          13 deterministic perturbation transforms
    registry.py            Artifact loading + checksum validation
    inference.py           Single/batch prediction glue
  services/
    prediction_service.py Ties preprocessing + registry + inference + calibration + uncertainty together
    batch_service.py       Multi-file and ZIP batch processing
    export_service.py      CSV/JSON export (CSV-injection safe)
    report_service.py      PDF report generation (ReportLab, in-memory)
    monitoring_service.py  Offline drift/monitoring signals
  ui/
    theme.py, components.py, charts.py, navigation.py, canvas.py, content.py, bootstrap.py
                        Shared dark-themed component library. canvas.py is
                        the one isolated, documented use of a non-pure-Python
                        frontend component (streamlit-drawable-canvas).
  utils/
    paths.py               Centralized, filesystem-independent paths
    security.py             ZIP-slip prevention, archive-bomb guards,
                        CSV-injection sanitization
    image_utils.py          Safe image decoding, EXIF correction, quality
                        diagnostics
    helpers.py, logging.py  Small shared utilities

scripts/
  train.py               Resumable training entry point (JSON-checkpointed
                        so it survives being run in short bursts)
  evaluate.py             One-time held-out test-set evaluation, writes
                        models/comparison.json
  calibrate.py            Temperature scaling fit on the validation split
  export_model.py         Promotes a checkpoint to the deployed model +
                        writes all models/*.json artifacts
  robustness_battery.py   Population-level robustness battery, writes
                        models/robustness.json

tests/                  129 pytest tests across 14 files (see docs below)
docs/                    This documentation set
models/                  Trained artifacts (see docs/MODEL_CARD.md)
models/_checkpoints/     Per-run training state (gitignored; regenerable)
```

## Why services exist as a separate layer

The original project put everything -- model loading, preprocessing, and
UI -- in one `app.py`. That meant the FastAPI service and CLI (which did
not exist yet) would each have had to reimplement preprocessing and
inference from scratch, with an obvious risk of the implementations
silently diverging. The `src/services/` layer exists specifically so that
`app.py`, `api/main.py`, and `cli/predict.py` are all thin wrappers around
the same `PredictionService`, `batch_service`, etc. -- one bug fix in
`src/data/preprocessing.py` fixes all three entry points at once.

## Data flow for a single prediction

1. Entry point (page, endpoint, or CLI command) receives raw image bytes.
2. `src/data/validator.py` checks size/format/decodability.
3. `src/data/preprocessing.py::preprocess_digit()` runs the 8-stage pipeline.
4. `src/services/prediction_service.py` calls `src/models/inference.py`
   for a raw softmax, then `src/models/calibration.py` for the
   temperature-scaled probability, then `src/models/uncertainty.py` for
   the entropy/margin/OOD label.
5. The result (`PredictionResult`) is returned to the entry point, which
   renders it (Streamlit), serializes it (FastAPI/Pydantic), or prints it
   (CLI).

## Reproducible training pipeline

`scripts/train.py -> scripts/evaluate.py -> scripts/calibrate.py -> scripts/export_model.py`

Each step reads/writes plain JSON, never pickle. `train.py` is resumable:
it persists `epochs_completed`, loss/accuracy history, and manually-tracked
learning-rate decay state to `models/_checkpoints/<run-name>/state.json`,
so a training run can be safely stopped and restarted from the last
completed epoch (this project's own build process was run inside a sandbox
that could not keep a single process alive for an entire training run, so
resumability was a hard requirement, not a nicety).
