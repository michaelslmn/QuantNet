"""Model registry for the volatility subsystem."""

from __future__ import annotations

from typing import Dict, List, Optional, Type

from .config import MODEL_LABELS, MODEL_ORDER, VolatilitySettings
from .models import (
    MODEL_CLASSES,
    BaseVolatilityModel,
    EGARCHModel,
    FIGARCHModel,
    GARCHModel,
    GJRGARCHModel,
    HARRVModel,
    HistoricalVolatilityModel,
    LSTMModel,
    RegimeHARRVModel,
    RollingStdModel,
)


def available_models(settings: VolatilitySettings) -> List[str]:
    """Configured *variance* models, always with the mandatory baseline first.

    ``settings.enabled_models`` also contains the auxiliary target ids
    (``direction_logit``, ``spike_classifier``, etc.).  Those targets are produced
    by the walk-forward target pipeline, not by the variance model registry, so
    they must never be passed to ``build_model``.
    """
    ordered = [
        m for m in MODEL_ORDER if m in settings.enabled_models and m in MODEL_CLASSES
    ]
    return ordered


def build_model(model_id: str, settings: VolatilitySettings) -> BaseVolatilityModel:
    if model_id not in MODEL_CLASSES:
        raise KeyError(
            f"unknown volatility model {model_id!r}; available: {sorted(MODEL_CLASSES)}"
        )
    return MODEL_CLASSES[model_id](settings)


def model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


__all__ = [
    "available_models",
    "build_model",
    "model_label",
    "MODEL_CLASSES",
    "HistoricalVolatilityModel",
    "RollingStdModel",
    "GARCHModel",
    "EGARCHModel",
    "GJRGARCHModel",
    "FIGARCHModel",
    "HARRVModel",
    "RegimeHARRVModel",
    "LSTMModel",
]
