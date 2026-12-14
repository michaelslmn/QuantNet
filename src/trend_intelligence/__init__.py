"""Trend Strength Intelligence for QuantNet AI.

A causal, walk-forward system that measures, classifies and forecasts trend
strength at 1h / 3h / 6h / 12h / 24h horizons.

Public surface
--------------
``settings_from_config``
    Resolve and validate the ``trend_intelligence:`` configuration block.
``compute_indicators``
    All causal trend indicators plus warm-up masking.
``label_frame``
    Current score (0-100), direction (BULL/BEAR/NEUTRAL) and category.
``build_target_frame``
    Forward-looking targets, one per horizon.  Never used as features.
``run_walk_forward``
    Strictly chronological walk-forward with immutable ledger writes.
``TrendIntelligenceAPI``
    Read-only standardized integration surface for other modules.

The package deliberately does not import the modelling stack at import time:
LightGBM / XGBoost / CatBoost / PyTorch are imported by the model that needs them,
so the dashboard and the indicators work even if a family is missing.
"""

from __future__ import annotations

from .api import TrendIntelligenceAPI, TrendSnapshot, get_trend_intelligence
from .classification import (
    category_from_score,
    category_label,
    label_frame,
    trend_direction,
    trend_score,
)
from .config import (
    DEFAULTS,
    TrendConfigError,
    TrendSettings,
    model_label,
    settings_are_enabled,
    settings_from_config,
)
from .indicators import INDICATOR_DOCS, IndicatorSet, compute_indicators
from .ledger import (
    append_outcomes,
    append_predictions,
    join_predictions_outcomes,
    read_outcomes,
    read_predictions,
)
from .targets import HorizonTargets, build_target_frame, target_documentation
from .walk_forward import TrendRunError, TrendRunResult, run_walk_forward

__all__ = [
    "DEFAULTS",
    "HorizonTargets",
    "INDICATOR_DOCS",
    "IndicatorSet",
    "TrendConfigError",
    "TrendIntelligenceAPI",
    "TrendRunError",
    "TrendRunResult",
    "TrendSettings",
    "TrendSnapshot",
    "append_outcomes",
    "append_predictions",
    "build_target_frame",
    "category_from_score",
    "category_label",
    "compute_indicators",
    "get_trend_intelligence",
    "join_predictions_outcomes",
    "label_frame",
    "model_label",
    "read_outcomes",
    "read_predictions",
    "run_walk_forward",
    "settings_are_enabled",
    "settings_from_config",
    "target_documentation",
    "trend_direction",
    "trend_score",
]
