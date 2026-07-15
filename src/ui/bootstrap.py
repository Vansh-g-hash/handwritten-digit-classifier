"""Streamlit-specific bootstrapping: cached model loading shared by every page.

This is the only place ``st.cache_resource`` wraps the model — every page
calls :func:`get_prediction_service` so the (relatively expensive) model
load happens once per server process, not once per page view.
"""

from __future__ import annotations

import streamlit as st

from src.models.registry import ArtifactError, load_active_model
from src.services.prediction_service import PredictionService
from src.utils.logging import configure_logging


@st.cache_resource(show_spinner="Loading DigitVision Lab model...")
def get_prediction_service() -> PredictionService:
    configure_logging()
    loaded = load_active_model()
    service = PredictionService(loaded)
    # Warm up: run one dummy inference so the first real prediction isn't slowed
    # down by TensorFlow's lazy graph tracing.
    import numpy as np

    dummy = np.zeros((28, 28, 1), dtype="float32")
    try:
        service.predict_from_gray_array((dummy[..., 0] * 255).astype("uint8"))
    except Exception:  # noqa: BLE001 - warmup is best-effort only
        pass
    return service


def require_model() -> PredictionService | None:
    """Load the model, showing a friendly error (not a traceback) if artifacts are missing."""
    try:
        return get_prediction_service()
    except ArtifactError as exc:
        st.error(
            "The trained model could not be loaded.\n\n"
            f"{exc}\n\n"
            "If you are running this locally, train and export a model first:\n\n"
            "```\npython scripts/train.py --architecture small_cnn\n"
            "python scripts/evaluate.py\n"
            "python scripts/calibrate.py --run-name small_cnn\n"
            "python scripts/export_model.py --run-name small_cnn\n```"
        )
        return None
    except Exception:  # noqa: BLE001
        st.error(
            "Something went wrong while loading the model. This has been logged; "
            "please try reloading the page. If the problem persists, check that "
            "TensorFlow is installed correctly for your platform."
        )
        return None
