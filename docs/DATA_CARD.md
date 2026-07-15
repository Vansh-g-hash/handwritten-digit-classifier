# Data Card -- MNIST

## Source

The MNIST handwritten-digit database (LeCun, Cortes, and Burges), loaded
via `tensorflow.keras.datasets.mnist.load_data()` -- the same public,
freely redistributable dataset the original project used. No new data
was collected for this project.

## Composition

- 70,000 grayscale images total, each 28x28 pixels, 10 balanced-ish classes
  (digits 0-9).
- Keras's built-in loader provides a 60,000/10,000 train/test split.

## Split used in this project

The single biggest bug found in the original project (docs/PROJECT_AUDIT.md,
section 3) was passing the 10,000-image test set directly as
`validation_data` during training -- meaning every "validation accuracy"
reported was actually test accuracy, with no held-out set left for honest
final reporting.

This project's fix (`src/data/loader.py::load_mnist_splits()`):

- **Train:** 54,000 images -- a stratified 90% of the original 60,000-image
  training set (`sklearn.model_selection.train_test_split(..., stratify=y_train_full)`)
- **Validation:** 6,000 images -- the remaining stratified 10% of the
  training set. Used for early stopping, learning-rate decay, and
  temperature-scaling calibration. Never used for final reported metrics.
- **Test:** 10,000 images -- the original, untouched MNIST test set. Used
  exactly once, in `scripts/evaluate.py`, for the final metrics reported in
  `models/metrics.json` and `models/comparison.json`.

Stratification guarantees each split has approximately the same per-class
proportions as the full dataset; `tests/test_training.py::test_no_train_test_leakage_in_real_split`
verifies (by hashing image arrays) that no test-set image appears in the
train or validation splits.

## Known dataset limitations (inherited from MNIST itself, not introduced here)

- MNIST digits are pre-segmented (one digit per image), size-normalized,
  and centered by the original NIST/MNIST curation process. Real-world
  handwriting captured by a phone camera or drawn on an arbitrary canvas
  does not arrive pre-segmented or pre-centered -- that gap is exactly why
  `src/data/preprocessing.py` exists, but it is a heuristic bridge, not a
  guarantee of MNIST-equivalent input quality.
- MNIST was collected from American Census Bureau employees and
  high-school students in the 1990s; it is not representative of global
  handwriting styles, left-handed writing conventions, or non-Latin
  numeral systems.
- Some published research has found small labeling-quality issues in a
  handful of MNIST test-set images (ambiguous or arguably mislabeled
  digits). This project has not independently re-audited MNIST's labels
  and treats them as ground truth, consistent with virtually all published
  MNIST benchmarks.

## Synthetic / non-MNIST data used elsewhere in this project

- `src/data/synthetic.py` generates simple non-digit patterns (blank
  canvases, random noise, solid fills) used only to sanity-check the
  uncertainty/OOD heuristics in tests -- these are not used for training.
- The Robustness Lab and `scripts/robustness_battery.py` apply synthetic,
  deterministic transforms (rotation, noise, blur, etc.) to real MNIST
  test-set images -- see docs/LIMITATIONS.md for what this battery does
  and does not simulate.

## Licensing

MNIST is widely distributed for research and educational use (Yann LeCun's
original MNIST page grants this dataset for public use). This project
does not redistribute the raw dataset; it is downloaded on demand via
Keras's own loader.
