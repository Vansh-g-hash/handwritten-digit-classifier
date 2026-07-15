# Limitations

This document is meant to be read alongside docs/MODEL_CARD.md. Nothing
in this project should be described, in the app or elsewhere, in stronger
terms than what's written here.

## Scope of the model

- Trained and evaluated exclusively on MNIST: single, centered, roughly
  28x28-scale grayscale digits. It has never seen multi-digit sequences,
  cursive script, non-Latin numerals, or handwriting styles outside
  MNIST's own (1990s American Census Bureau employees and high-school
  students) sample.
- 99.33% test accuracy is a real, measured number on MNIST's held-out test
  set -- it is not a claim about accuracy on arbitrary real-world photos of
  handwriting, which this project has not benchmarked against any labeled
  real-world dataset.
- Multi-digit "sequence recognition" (Batch Recognition page) uses
  classical connected-components segmentation, not a trained detector. It
  is explicitly labeled experimental in the UI and will very likely
  mis-segment touching or overlapping digits.

## Preprocessing is heuristic, not guaranteed

- Inversion detection (bright-vs-dark polarity) is a border-vs-interior
  mean-intensity heuristic. It can misfire for unusual framings (e.g. a
  digit drawn with a border matching its own color, or an image where the
  digit itself touches every edge). A manual override exists for exactly
  this reason -- see docs/PREPROCESSING.md.
- Otsu thresholding assumes a roughly bimodal intensity distribution
  (foreground vs. background). Noisy or unevenly lit photos can produce a
  poor threshold.
- None of this preprocessing can rescue an image that is fundamentally not
  MNIST-like (e.g. a photo of printed text, a non-digit symbol, or a
  heavily cluttered background).

## Confidence, calibration, and uncertainty are not guarantees

- Calibration (temperature scaling) was fit once on a 6,000-image
  validation split. It corrects *aggregate* over/under-confidence on that
  split's distribution; it does not guarantee well-calibrated
  probabilities for input that differs from MNIST's distribution (e.g. a
  real photo).
- The uncertainty/OOD heuristics (`src/models/uncertainty.py`) combine
  calibrated max probability, predictive entropy, and confidence margin
  into a three-way label (confident/uncertain/low_confidence) and a
  three-way OOD status. These are cheap, dependency-light signals chosen
  for interpretability, not a formally validated out-of-distribution
  detector (e.g. no Mahalanobis distance, no dedicated OOD training, no
  ODIN/energy-based scoring). A "likely in distribution" label is not a
  certainty, and a "possibly out of distribution" label is not a
  guarantee something is actually anomalous.
- Softmax confidence, even calibrated, is not the same as the true
  probability the prediction is correct for any single input -- calibration
  metrics (ECE, Brier, NLL) describe aggregate behavior across many
  predictions, not per-prediction certainty.

## Robustness testing is a narrow, synthetic slice

- The robustness battery (`scripts/robustness_battery.py`,
  `models/robustness.json`) applies 13 deterministic, hand-written
  transforms (rotation, translation, scaling, noise, blur, contrast/
  brightness change, stroke thickening/thinning, partial occlusion,
  inversion, JPEG compression) at 3 severities each, on a fixed 800-image
  sample of the MNIST test set.
- This is **not** an adversarial-robustness benchmark. It does not include
  gradient-based adversarial attacks (FGSM, PGD, etc.), and a model
  scoring well here says nothing about its robustness to adversarially
  crafted input.
- The 800-image sample and the specific transform parameters are fixed
  choices for reproducibility -- they are one reasonable slice of possible
  real-world variation, not an exhaustive one. A different sample size,
  transform set, or severity range could produce different relative
  rankings between architectures.
- The finding that `small_cnn` (99.33% accuracy, 81.7% mean robustness)
  outperformed the more heavily regularized `improved_cnn` (97.06%
  accuracy, 61.8% mean robustness) is a real, measured result from this
  specific comparison -- not a general claim that batch normalization,
  dropout, or L2 regularization are ineffective. Different hyperparameters,
  a longer training budget, or a larger architecture search could plausibly
  change this outcome; this project did not do an exhaustive hyperparameter
  sweep for any of the four architectures.

## Explainability caveats

See docs/EXPLAINABILITY.md in full -- in short, attribution maps show
correlation between input regions and model output, not proof of causal
reasoning, and this project has not run formal sanity checks (e.g.
model-randomization tests) on its own explainability outputs.

## Engineering / infrastructure limitations

- All benchmarks (latency, training time) were measured on a single
  CPU-only sandbox environment (aarch64/Linux, no GPU) -- see
  `models/metadata.json`'s `benchmark_environment` field. Latency will
  differ substantially on other hardware.
- Test coverage is 74% overall (85-100% on core `src/models`/`src/data`
  logic; lower on Streamlit UI page files, which are smoke-tested via a
  live server check rather than unit-tested line-by-line, since Streamlit
  page scripts execute top-to-bottom against a live session and are not
  naturally unit-testable in isolation).
- No independent fairness or demographic-bias evaluation was performed;
  MNIST carries no demographic labels, so there is no basis in this
  dataset for such an analysis (see docs/DATA_CARD.md and
  docs/MODEL_CARD.md's Ethical Considerations section).

## What would need to change before any production or high-stakes use

This project is explicitly an education/demo system (see docs/MODEL_CARD.md,
"Out-of-scope uses"). Before any use beyond that, at minimum: evaluation on
a real-world labeled dataset (not just MNIST), a formal OOD/anomaly
detector, adversarial-robustness testing, a fairness/bias audit if any
demographic dimension became relevant, and a human-in-the-loop review
step for any consequential decision.
