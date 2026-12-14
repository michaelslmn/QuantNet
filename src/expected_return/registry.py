"""Model registry and availability reporting.

The registry never imports an optional library at module import time; callers
that ask for availability get a boolean and a reason.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .config import MODEL_LABELS, MODEL_ORDER, ExpectedReturnSettings
from .models import available_model_families


def available_models() -> Dict[str, bool]:
    return available_model_families()


def registry_summary(settings: ExpectedReturnSettings) -> pd.DataFrame:
    """One row per model family with enabled/importable status."""
    families = available_model_families()
    rows: List[Dict[str, Any]] = []
    for model_id in MODEL_ORDER:
        if model_id in {"ensemble_equal", "ensemble_weighted"}:
            rows.append(
                {
                    "model": model_id,
                    "label": MODEL_LABELS.get(model_id, model_id),
                    "enabled": model_id in settings.enabled_models,
                    "library": "numpy",
                    "library_available": True,
                    "note": "Derived from the fitted base models.",
                }
            )
            continue
        library = {
            "zero": "numpy",
            "ridge": "scikit-learn",
            "lightgbm": "lightgbm",
            "xgboost": "xgboost",
            "quantile": "lightgbm",
            "catboost": "catboost",
        }.get(model_id, "unknown")
        key = {
            "zero": None,
            "ridge": None,
            "lightgbm": "lightgbm",
            "xgboost": "xgboost",
            "quantile": "lightgbm",
            "catboost": "catboost",
        }.get(model_id)
        ok = True if key is None else bool(families.get(key, False))
        rows.append(
            {
                "model": model_id,
                "label": MODEL_LABELS.get(model_id, model_id),
                "enabled": model_id in settings.enabled_models,
                "library": library,
                "library_available": ok,
                "note": "" if ok else f"{library} is not importable; enable after installing it.",
            }
        )
    return pd.DataFrame(rows)
