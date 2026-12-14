"""Volatility forecasting subsystem.

Public entry points
-------------------
* :func:`src.volatility.config.settings_from_config` -- validated configuration;
* :func:`src.volatility.targets.future_realized_variance` -- the target;
* :func:`src.volatility.walk_forward.run_walk_forward` -- chronological evaluation;
* :func:`src.volatility.ledger.load_forecasts` -- durable historical forecasts.

The package never writes ``config/default.yaml`` and never places a forecast in
the realised series at its origin.
"""

from .config import (
    MODEL_LABELS,
    MODEL_ORDER,
    Horizon,
    VolatilityConfigError,
    VolatilitySettings,
    settings_are_enabled,
    settings_from_config,
)
from .evaluation import (
    Metric,
    circular_block_bootstrap,
    metric_table,
    metrics_by_horizon,
    paired_comparison,
    point_metrics,
    qlike,
    rank_models,
    oos_r2,
    directional_accuracy,
    rank_correlation,
    brier_score,
    log_loss_score,
    ece_score,
    precision_recall_pr_auc,
    regime_classification_metrics,
)
from .ledger import (
    dataset_hash,
    load_evaluations,
    load_forecasts,
    make_forecast_id,
)
from .models import (
    GARCHModel,
    GJRGARCHModel,
    HARRVModel,
    HistoricalVolatilityModel,
    LSTMModel,
    RegimeHARRVModel,
)
from .registry import available_models, build_model
from .targets import (
    SpacingError,
    future_realized_variance,
    log_returns,
    trailing_volatility,
    validate_spacing,
)
from .walk_forward import VolatilityResult, forecast_latest, run_walk_forward

__all__ = [
    "MODEL_LABELS",
    "MODEL_ORDER",
    "Horizon",
    "VolatilityConfigError",
    "VolatilitySettings",
    "settings_are_enabled",
    "settings_from_config",
    "Metric",
    "circular_block_bootstrap",
    "metric_table",
    "metrics_by_horizon",
    "paired_comparison",
    "point_metrics",
    "qlike",
    "rank_models",
    "oos_r2",
    "directional_accuracy",
    "rank_correlation",
    "brier_score",
    "log_loss_score",
    "ece_score",
    "precision_recall_pr_auc",
    "regime_classification_metrics",
    "dataset_hash",
    "load_evaluations",
    "load_forecasts",
    "make_forecast_id",
    "GARCHModel",
    "GJRGARCHModel",
    "HARRVModel",
    "HistoricalVolatilityModel",
    "LSTMModel",
    "RegimeHARRVModel",
    "available_models",
    "build_model",
    "SpacingError",
    "future_realized_variance",
    "log_returns",
    "trailing_volatility",
    "validate_spacing",
    "VolatilityResult",
    "forecast_latest",
    "run_walk_forward",
]
