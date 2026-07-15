#!/usr/bin/env python3
"""Command-line digit prediction, reusing the shared prediction service.

Usage:
    python -m cli.predict image.png
    python -m cli.predict image.png --top-k 3
    python -m cli.predict ./images --recursive
    python -m cli.predict image.png --json

Exit codes:
    0 - success
    1 - one or more files failed to process
    2 - invalid arguments / path not found
    3 - model artifacts missing or incompatible
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CONFIG
from src.models.registry import ArtifactError, load_active_model
from src.services.prediction_service import PredictionService
from src.utils.logging import configure_logging, get_logger, sanitize_filename

logger = get_logger(__name__)


def _iter_image_paths(root: Path, recursive: bool) -> list[Path]:
    if root.is_file():
        return [root]
    pattern = "**/*" if recursive else "*"
    exts = set(CONFIG.upload.allowed_extensions)
    return sorted(p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in exts)


def _predict_one(service: PredictionService, path: Path, top_k: int) -> dict:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return {"file": sanitize_filename(path.name), "ok": False, "error": f"Could not read file: {exc}"}

    outcome = service.predict_from_bytes(data, path.name)
    if not outcome.ok or outcome.prediction is None:
        return {
            "file": sanitize_filename(path.name),
            "ok": False,
            "error": "; ".join(outcome.errors or ["invalid image"]),
        }

    pred = outcome.prediction
    return {
        "file": sanitize_filename(path.name),
        "ok": True,
        "predicted_class": pred.predicted_class,
        "calibrated_probability": round(pred.calibrated_probability, 4),
        "top_k": [
            {"class": tk.class_name, "calibrated_probability": round(tk.calibrated_probability, 4)}
            for tk in pred.top_k[:top_k]
        ],
        "uncertainty_category": pred.uncertainty.category,
        "ood_status": pred.uncertainty.ood_status,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cli.predict", description="Predict handwritten digits from image file(s)."
    )
    parser.add_argument("path", help="Path to an image file or a directory of images.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to include.")
    parser.add_argument("--recursive", action="store_true", help="Recurse into subdirectories.")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON instead of text.")
    args = parser.parse_args(argv)

    configure_logging()
    target = Path(args.path).expanduser()
    if not target.exists():
        print(f"Error: path not found: {args.path}", file=sys.stderr)
        return 2

    paths = _iter_image_paths(target, args.recursive)
    if not paths:
        print(f"Error: no supported image files found at {args.path}", file=sys.stderr)
        return 2

    try:
        loaded = load_active_model()
    except ArtifactError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 3

    service = PredictionService(loaded)
    results = [_predict_one(service, p, args.top_k) for p in paths]

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            if r["ok"]:
                print(
                    f"{r['file']}: {r['predicted_class']} "
                    f"({r['calibrated_probability'] * 100:.1f}% calibrated confidence, "
                    f"uncertainty={r['uncertainty_category']}, ood={r['ood_status']})"
                )
            else:
                print(f"{r['file']}: FAILED — {r['error']}")

    return 1 if any(not r["ok"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
