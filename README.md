# DigitVision Lab

An interactive computer-vision laboratory for handwritten-digit
recognition -- calibrated confidence, uncertainty analysis, model
explainability, robustness testing, and deep-learning education, built on
TensorFlow/Keras and Streamlit.

This is a rebuild of an earlier, much simpler "Handwritten Digit
Classifier" project. The full audit of that original code -- including a
train/test-leakage bug that made its reported accuracy untrustworthy -- is
in [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md), and every design
decision below traces back to a finding in that audit.

## What it does

- **Draw or upload a digit** and get a calibrated prediction with
  confidence, an uncertainty label, and an out-of-distribution signal --
  never just a bare softmax number presented as ground truth.
- **Batch-process** many images or a ZIP archive, with CSV/JSON/PDF export.
- **Explore predictions** with raw-vs-calibrated probability charts and
  the model's own top-k alternatives.
- **See why**, via Grad-CAM, saliency, integrated gradients, and occlusion
  sensitivity, compared side by side.
- **Stress-test the model** interactively (rotate, blur, add noise,
  occlude) or view a reproducible 13-transform battery run across the full
  test set.
- **Inspect errors** with a live confusion matrix and a misclassification
  browser over the real held-out test set.
- **Compare architectures** on identical, real, measured metrics -- not
  claims.
- **Use it as an API or CLI**, not just a UI -- the exact same
  preprocessing and inference code backs all three.

## Real, measured results (not estimates)

Four architectures were trained and evaluated on the same held-out
10,000-image MNIST test set. Full numbers, methodology, and caveats are in
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md); the deployed model is
`small_cnn`:

| Architecture | Params | Test accuracy | Robustness\* |
|---|---:|---:|---:|
| baseline_dense | 109,386 | 98.03% | 69.5% |
| **small_cnn (deployed)** | 225,034 | **99.33%** | **81.7%** |
| small_cnn_augmented | 225,034 | 99.07% | 77.8% |
| improved_cnn_no_aug | 33,242 | 97.30% | 59.3% |
| improved_cnn | 33,242 | 97.06% | 61.8% |

\* Mean retained accuracy across a 13-transform x 3-severity robustness
battery on an 800-image test-set sample (`models/robustness.json`).

Calibration (temperature scaling, fit on the validation split only):
Expected Calibration Error dropped from 0.0508 to 0.0032, Brier score from
0.0173 to 0.0130.

The genuinely interesting finding here: the simpler, original 2-conv-layer
`small_cnn` beat the more heavily regularized `improved_cnn` (BatchNorm +
Dropout + L2 + GlobalAveragePooling) on *both* accuracy and robustness
within this training budget -- documented honestly in
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and on the in-app Model
Comparison page, rather than assumed away.

## Tech stack

Python, TensorFlow 2.17 / Keras, Streamlit (+ one isolated
`streamlit-drawable-canvas` component for the drawing pad -- the only
non-pure-Python piece of the UI), FastAPI, scikit-learn, OpenCV
(headless), Matplotlib, ReportLab, pytest. No paid APIs anywhere.

## Project structure

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full layout and
a data-flow diagram. In short:

```
app.py            Streamlit home page
pages/            11 Streamlit pages (Draw, Upload, Batch, Explorer, ...)
api/main.py       FastAPI service
cli/predict.py    Command-line predictor
src/              config, data, models, services, ui, utils
scripts/          train / evaluate / calibrate / export_model / robustness_battery
models/           trained artifacts (metadata, metrics, calibration, ...)
tests/            129 pytest tests
docs/             this documentation set
```

## Quick start

```bash
git clone <this-repo>
cd handwritten-digit-classifier
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The repository already includes a trained,
evaluated, and calibrated model under `models/` -- no training required to
try it.

### Also available

```bash
# FastAPI service
python -m uvicorn api.main:app --reload --port 8000

# CLI
python -m cli.predict path/to/digit.png --top-k 3
python -m cli.predict ./a_folder_of_images --recursive --json
```

### Development

```bash
pip install -r requirements.txt -r requirements-dev.txt
make test           # pytest (129 tests)
make coverage        # pytest + coverage report (74% overall)
make lint             # ruff
make format-check     # black --check
make type-check       # mypy
```

Or without `make`: see the `Makefile` for the exact commands each target
runs.

### Reproducing the training pipeline

```bash
python scripts/train.py --architecture small_cnn --run-name small_cnn
# resumable: re-run the line above until it converges or hits --max-epochs
python scripts/evaluate.py --run-names small_cnn
python scripts/calibrate.py --run-name small_cnn
python scripts/export_model.py --run-name small_cnn
python scripts/robustness_battery.py --run-names small_cnn
```

### Docker

```bash
docker build -t digitvision-lab .
docker run --rm -p 8501:8501 digitvision-lab
```

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for Streamlit Community
Cloud instructions (the recommended path -- no Docker needed) and Compose
usage.

## Documentation

| Document | Contents |
|---|---|
| [`docs/PROJECT_AUDIT.md`](docs/PROJECT_AUDIT.md) | What the original project got wrong, and why |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layout, data flow, Mermaid diagram |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Full model card: architectures compared, metrics, calibration |
| [`docs/DATA_CARD.md`](docs/DATA_CARD.md) | MNIST dataset details and the train/val/test split fix |
| [`docs/PREPROCESSING.md`](docs/PREPROCESSING.md) | The 8-stage digit preprocessing pipeline |
| [`docs/EXPLAINABILITY.md`](docs/EXPLAINABILITY.md) | Grad-CAM, saliency, integrated gradients, occlusion -- and their caveats |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | What this system does not do or guarantee |
| [`docs/SECURITY.md`](docs/SECURITY.md) | ZIP-slip, archive-bomb, CSV-injection defenses, and what's out of scope |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Streamlit Cloud, Docker, and local dev instructions |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed in this rebuild |

## Migrating from the old layout

This rebuild supersedes `model.py`, `digit_model.h5`, and `labels.pkl`
(the original training script and its legacy H5/pickle artifacts -- see
`docs/PROJECT_AUDIT.md` for why). They're left in place for you to review
and remove locally, since this environment could not delete files
directly from the repository it was building in:

```bash
git rm model.py digit_model.h5 labels.pkl
```

`model.py` itself has been replaced with a short deprecation notice
pointing at `scripts/train.py`.

## Limitations (short version)

This is an education/demo system trained on MNIST -- single, centered,
roughly 28x28-scale digits. It is not validated for cheques, legal
records, exam sheets, medical records, identity documents, or any
security-sensitive handwriting, and none of its confidence, uncertainty,
or robustness numbers are a guarantee of correctness on input unlike
MNIST. Full details in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## License

MIT -- see [`LICENSE`](LICENSE).
