"""Fixed, non-configurable constants (as opposed to src/config.py, which
holds values that are meant to be tunable via environment variables)."""

from __future__ import annotations

APP_NAME = "DigitVision Lab"
APP_TAGLINE = (
    "An interactive computer-vision laboratory for handwritten-digit "
    "recognition, uncertainty analysis, model explainability, robustness "
    "testing, and deep-learning education."
)
APP_VERSION = "1.0.0"

CLASS_NAMES: list[str] = [str(i) for i in range(10)]
NUM_CLASSES = 10
IMAGE_SIZE = 28  # model input is IMAGE_SIZE x IMAGE_SIZE x 1
PREPROCESSING_VERSION = "2.0.0"

UNCERTAINTY_LABELS = ("confident", "uncertain", "low_confidence")
OOD_LABELS = ("likely_in_distribution", "uncertain", "possibly_out_of_distribution")

LIMITATIONS_SUMMARY = (
    "This system is trained and evaluated on MNIST-style centred, single, "
    "black-and-white digits. It is a research and education demo: it is not "
    "validated for cheques, legal records, exam sheets, medical records, "
    "identity documents, financial transactions, or any security-sensitive "
    "handwriting, and its confidence scores are not a guarantee of correctness."
)
