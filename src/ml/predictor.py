"""
Loads the trained TensorFlow model and label list, and exposes a simple
prediction API used by the document upload pipeline.
"""
import json
import os
from typing import Optional, Tuple

import numpy as np

from config.settings import settings

_model = None
_labels = None


def _lazy_load():
    global _model, _labels
    if _model is None:
        if not os.path.exists(settings.model_path):
            raise FileNotFoundError(
                f"No trained model found at {settings.model_path}. "
                "Run `python -m src.ml.train_classifier` first."
            )
        import tensorflow as tf
        _model = tf.keras.models.load_model(settings.model_path)

        with open(settings.labels_path) as f:
            _labels = json.load(f)
    return _model, _labels


def predict_category(text: str) -> Tuple[Optional[str], Optional[float]]:
    """Return (predicted_label, confidence_0_to_1). Returns (None, None) if
    no model has been trained yet, so upload flow can degrade gracefully."""
    try:
        model, labels = _lazy_load()
    except FileNotFoundError:
        return None, None

    # Truncate very long documents to keep inference fast; the model's
    # internal TextVectorization layer will further truncate to max_len.
    snippet = text[:5000] if text else ""
    probs = model.predict(np.array([snippet]), verbose=0)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    return labels[idx], confidence
