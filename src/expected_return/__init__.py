"""Expected Return Forecasting Engine for QuantNet AI.

A causal, walk-forward system that forecasts ``ln(C[t+h]/C[t])`` at
1h / 3h / 6h / 12h / 24h horizons on 15-minute bars.

Public surface
--------------
``settings_from_config``
    Resolve and validate the ``expected_return:`` configuration block.
``build_feature_matrix``
    Causal features grouped by momentum/trend/volatility/regime/volume/time.
``build_target_frame``
    Forward log-return targets, one per horizon.  Never used as features.
``run_walk_forward``
    Strictly chronological walk-forward with an immutable ledger.
``ExpectedReturnAPI``
    Read-only, cutoff-aware lookup of the latest persisted forecast.

The modelling stack is imported lazily so the dashboard and the feature/target
code work even when an optional library (LightGBM/XGBoost/CatBoost/arch) is
missing; a missing family is reported, never faked.
"""

from __future__ import annotations

from .api import (
    ExpectedReturnAPI,
    ExpectedReturnSnapshot,
    api_documentation,
    get_expected_return,
)
from .config import (
    DEFAULTS,
    FEATURE_GROUPS,
    MODEL_LABELS,
    MODEL_ORDER,
    ExpectedReturnConfigError,
    ExpectedReturnSettings,
    Horizon,
    horizon_catalog,
    model_label,
    settings_are_enabled,
    settings_from_config,
)
from .evaluation import (
    build_evaluation_bundle,
    economic_simulation,
    interval_coverage,
    metric_table,
    paired_bootstrap,
    period_breakdown,
    pinball_loss,
    regime_breakdown,
    regression_metrics,
)
from .features import FeatureBundle, build_feature_matrix, feature_importance_frame
from .ledger import (
    append_outcomes,
    append_predictions,
    join_predictions_outcomes,
    ledger_meta,
    read_outcomes,
    read_predictions,
)
from .models import (
    BaseExpectedReturnModel,
    CatBoostModel,
    ExpectedReturnModelError,
    LightGBMModel,
    QuantileModel,
    RidgeModel,
    XGBoostModel,
    ZeroModel,
    available_model_families,
    build_model,
)
from .reporting import (
    causal_join,
    coverage_table,
    forecast_panel,
    forecasts_at_or_before,
    horizon_comparison,
    latest_forecast,
    load_ledger,
    model_comparison,
    outcomes_at_or_before,
    prediction_history,
    readiness_summary,
    recent_outcome_status,
    resolve_cutoff,
    volatility_diagnostics,
)
from .targets import (
    TargetFrame,
    build_target_frame,
    direction_labels,
    forward_log_return,
    log_to_simple,
)
from .volatility import (
    HorizonVolatility,
    VolatilityCurve,
    annualize_horizon,
    direction_probabilities,
    garch_curve,
    har_curve,
    horizon_volatility_curve,
    trailing_curve,
)
from .walk_forward import (
    ExpectedReturnRunError,
    ExpectedReturnRunResult,
    forecast_latest,
    run_walk_forward,
)

__all__ = [
    "BaseExpectedReturnModel",
    "CatBoostModel",
    "DEFAULTS",
    "ExpectedReturnAPI",
    "ExpectedReturnConfigError",
    "ExpectedReturnModelError",
    "ExpectedReturnRunError",
    "ExpectedReturnRunResult",
    "ExpectedReturnSettings",
    "ExpectedReturnSnapshot",
    "FEATURE_GROUPS",
    "FeatureBundle",
    "Horizon",
    "HorizonVolatility",
    "LightGBMModel",
    "MODEL_LABELS",
    "MODEL_ORDER",
    "QuantileModel",
    "RidgeModel",
    "TargetFrame",
    "VolatilityCurve",
    "XGBoostModel",
    "ZeroModel",
    "annualize_horizon",
    "api_documentation",
    "append_outcomes",
    "append_predictions",
    "forecast_latest",
    "available_model_families",
    "build_evaluation_bundle",
    "build_feature_matrix",
    "build_model",
    "build_target_frame",
    "causal_join",
    "coverage_table",
    "direction_labels",
    "direction_probabilities",
    "economic_simulation",
    "feature_importance_frame",
    "forecast_panel",
    "forecasts_at_or_before",
    "forward_log_return",
    "garch_curve",
    "get_expected_return",
    "har_curve",
    "horizon_catalog",
    "horizon_comparison",
    "horizon_volatility_curve",
    "interval_coverage",
    "join_predictions_outcomes",
    "latest_forecast",
    "ledger_meta",
    "load_ledger",
    "log_to_simple",
    "metric_table",
    "model_comparison",
    "model_label",
    "outcomes_at_or_before",
    "paired_bootstrap",
    "period_breakdown",
    "pinball_loss",
    "prediction_history",
    "readiness_summary",
    "read_outcomes",
    "read_predictions",
    "recent_outcome_status",
    "regime_breakdown",
    "regression_metrics",
    "resolve_cutoff",
    "run_walk_forward",
    "settings_are_enabled",
    "settings_from_config",
    "trailing_curve",
    "volatility_diagnostics",
]
