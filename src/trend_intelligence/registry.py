"""Model registry for the trend-intelligence subsystem.

The registry is the single place that maps a configuration name to a class, so
the walk-forward engine never imports model families directly.  Enabling or
disabling a family is a configuration decision; a family that is enabled but
cannot be imported (for example PyTorch is absent) is reported as a failed fit
rather than silently skipped.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Type

from .config import MODEL_LABELS, MODEL_ORDER, TrendSettings, model_label
from .models import (
    BaseTrendModel,
    CatBoostModel,
    LightGBMModel,
    LightGBMRegimeModel,
    LSTMModel,
    PersistenceModel,
    TCNModel,
    XGBoostModel,
)

MODEL_CLASSES: Dict[str, Type[BaseTrendModel]] = {
    "persistence": PersistenceModel,
    "lightgbm": LightGBMModel,
    "xgboost": XGBoostModel,
    "catboost": CatBoostModel,
    "lightgbm_regime": LightGBMRegimeModel,
    "tcn": TCNModel,
    "lstm": LSTMModel,
}


def available_models() -> List[str]:
    return list(MODEL_ORDER)


def available_families() -> List[str]:
    """Families that are importable in this environment."""
    present: List[str] = []
    for name in MODEL_ORDER:
        if name in {"persistence"}:
            present.append(name)
        elif name in {"lightgbm", "lightgbm_regime"}:
            try:
                import lightgbm  # noqa: F401

                present.append(name)
            except Exception:
                continue
        elif name == "xgboost":
            try:
                import xgboost  # noqa: F401

                present.append(name)
            except Exception:
                continue
        elif name == "catboost":
            try:
                import catboost  # noqa: F401

                present.append(name)
            except Exception:
                continue
        elif name in {"tcn", "lstm"}:
            try:
                import torch  # noqa: F401

                present.append(name)
            except Exception:
                continue
    return present


def enabled_model_ids(settings: TrendSettings) -> List[str]:
    """Configured models that exist in the registry, in canonical order."""
    return [m for m in settings.enabled_models if m in MODEL_CLASSES]


def build_model(model_id: str, settings: TrendSettings) -> BaseTrendModel:
    if model_id not in MODEL_CLASSES:
        raise KeyError(f"unknown trend model {model_id!r}; known: {sorted(MODEL_CLASSES)}")
    return MODEL_CLASSES[model_id](settings)


def build_models(settings: TrendSettings) -> Dict[str, BaseTrendModel]:
    return {model_id: build_model(model_id, settings) for model_id in enabled_model_ids(settings)}


def registry_summary(settings: TrendSettings) -> List[Dict[str, Any]]:
    present = set(available_families())
    rows: List[Dict[str, Any]] = []
    for model_id in enabled_model_ids(settings):
        cls = MODEL_CLASSES[model_id]
        rows.append(
            {
                "model": model_id,
                "label": model_label(model_id),
                "class": cls.__name__,
                "feature_set": getattr(cls, "feature_set", "base"),
                "requires_hmm": bool(getattr(cls, "requires_regime", False)),
                "available": model_id in present,
                "enabled": True,
            }
        )
    return rows
