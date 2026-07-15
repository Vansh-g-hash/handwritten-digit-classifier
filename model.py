"""DEPRECATED — superseded by the reproducible training pipeline in scripts/train.py.

This file is the original project's training script, kept only for
historical reference (see docs/PROJECT_AUDIT.md for a full audit of what
was wrong with it: no validation split, test-set-as-validation leakage,
no seeding, no calibration, legacy H5 + pickle artifacts).

Do not run this file. Use instead:

    python scripts/train.py --architecture small_cnn
    python scripts/evaluate.py
    python scripts/calibrate.py --run-name small_cnn
    python scripts/export_model.py --run-name small_cnn

This file, ``digit_model.h5``, and ``labels.pkl`` are safe to delete from
your local checkout (``git rm model.py digit_model.h5 labels.pkl``) once
you have generated new artifacts under ``models/`` with the commands above.
"""

raise SystemExit(
    "model.py is deprecated. Run `python scripts/train.py --architecture small_cnn` instead. "
    "See docs/PROJECT_AUDIT.md for why this script was replaced."
)
