"""Static, reused text content blocks (limitations, privacy, intended use).

Centralizing this copy means the Home page, About page, and PDF reports all
say exactly the same thing about limitations and privacy rather than
drifting into inconsistent claims over time.
"""

from __future__ import annotations

PRIVACY_STATEMENT = (
    "Images you draw or upload are processed in memory for the current session only. "
    "DigitVision Lab does not permanently store uploaded images, does not log raw image "
    "bytes or pixel data, and does not send your images to any third-party service. "
    "Filenames are hashed before being written to logs. Batch/ZIP uploads are extracted "
    "to a temporary directory that is deleted immediately after processing."
)

LIMITATIONS_BULLETS = [
    "The model is trained and evaluated on MNIST-style input: centred, single, "
    "roughly 28x28-scale black-and-white handwritten digits.",
    "High accuracy on the MNIST test set does not guarantee reliable performance on "
    "camera photos, coloured backgrounds, marker drawings, low-resolution scans, or "
    "other real-world handwriting styles — this is a known domain-shift limitation.",
    "Softmax confidence (raw or calibrated) reflects the model's internal certainty, "
    "not a guarantee of correctness.",
    "Out-of-distribution detection is heuristic; it can miss unusual inputs and can "
    "flag unusual-but-valid digits as uncertain.",
    "The experimental multiple-digit mode uses classical segmentation, not a trained "
    "detector, and can fail on touching or overlapping digits.",
    "This system is a research and education demo. It is not validated for cheques, "
    "legal records, exam sheets, medical records, identity documents, financial "
    "transactions, or other security-sensitive or high-stakes handwriting.",
]

INTENDED_USE = (
    "Demonstrating CNN-based image classification, exploring preprocessing and "
    "explainability, comparing model architectures, studying calibration and "
    "uncertainty, and testing robustness — for education, portfolio, and research "
    "purposes."
)

INAPPROPRIATE_USE = (
    "Any high-stakes, legal, medical, financial, or identity-verification use case, "
    "or any deployment where an incorrect prediction could cause real harm."
)

MODEL_TRUST_STATEMENT = (
    "DigitVision Lab only ever loads model artifacts produced by this repository's "
    "own training pipeline (scripts/train.py / scripts/export_model.py), validated "
    "against a stored checksum and metadata at startup. It never loads user-uploaded "
    "model files of any kind (Keras, H5, SavedModel, pickle, or joblib)."
)
