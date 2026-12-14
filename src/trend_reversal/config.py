"""Configuration for the Trend Reversal Intelligence subsystem.

Everything is driven by the ``trend_reversal:`` block in
``config/default.yaml``.  This module never writes that file.  It resolves the
block into typed values, validates every field with an error that names it, and
records a stable hash so a stored prediction can be audited later.

Units and conventions
---------------------
* Bars are 15-minute candles by default; a row stamped ``T`` is the candle that
  closed at ``T``.  A horizon of ``h`` bars is *forward* time, never lookback.
* "Bars" and "hours" are kept separate.  ``1h/3h/6h/12h/24h`` map to
  ``4/12/24/48/96`` fifteen-minute bars, and are configurable.
* Trend states are ``Bullish`` / ``Bearish`` / ``Sideways``.
* Outcomes are mutually exclusive *within a trend*: ``continuation``,
  ``to_bullish``, ``to_bearish``.  A Bullish origin can only continue or go to
  Bearish; a Bearish origin can only continue or go to Bullish; a Sideways
  origin can do any of the three.
* Probabilities are in ``[0, 1]``; display converts to percent only at the UI
  boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..config import Config, load_config, resolve_path

TREND_CLASSES: Tuple[str, ...] = ("Bullish", "Bearish", "Sideways")
OUTCOME_CLASSES: Tuple[str, ...] = ("continuation", "to_bullish", "to_bearish")

MODEL_ORDER: Tuple[str, ...] = (
    "logistic_regression",
    "lightgbm",
    "xgboost",
    "random_forest",
)

MODEL_LABELS: Dict[str, str] = {
    "logistic_regression": "Logistic regression",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "random_forest": "Random forest",
}

DIRECTION_TRANSITIONS: Dict[str, Tuple[str, str]] = {
    "Bullish": ("continuation", "to_bearish"),
    "Bearish": ("continuation", "to_bullish"),
    "Sideways": ("continuation", "to_bullish", "to_bearish"),
}

RISK_CLASSES: Tuple[Tuple[float, str], ...] = (
    (20.0, "Very Low"),
    (40.0, "Low"),
    (60.0, "Moderate"),
    (80.0, "High"),
    (100.0, "Very High"),
)


class TrendReversalConfigError(ValueError):
    """A malformed ``trend_reversal`` block, with the field named."""


@dataclass(frozen=True)
class Horizon:
    label: str
    bars: int
    bar_minutes: int = 15

    @property
    def hours(self) -> float:
        """Forward wall-clock hours implied by the configured bar duration."""
        return float(self.bars) * float(self.bar_minutes) / 60.0


@dataclass
class TrendReversalSettings:
    symbol: str
    timeframe: str
    bar_minutes: int
    horizons: Tuple[Horizon, ...]
    primary_horizon: str

    data: Dict[str, Any]
    labels: Dict[str, Any]
    features: Dict[str, Any]
    trend: Dict[str, Any]
    stages: Dict[str, Any]
    risk_bands: Tuple[Tuple[float, str], ...]

    models: Dict[str, Dict[str, Any]]
    enabled_models: Tuple[str, ...]
    calibration: str

    walk_forward: Dict[str, Any]
    evaluation: Dict[str, Any]
    api: Dict[str, Any]
    runtime: Dict[str, Any]

    artifacts_dir: Path
    ledger_file: str
    outcomes_file: str
    experiments_subdir: str

    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def horizon_bars(self) -> Dict[str, int]:
        return {h.label: h.bars for h in self.horizons}

    @property
    def max_horizon_bars(self) -> int:
        return max(h.bars for h in self.horizons)

    @property
    def primary_bars(self) -> int:
        return self.horizon_bars[self.primary_horizon]

    def horizon(self, label: str) -> Horizon:
        for item in self.horizons:
            if item.label == str(label):
                return item
        raise KeyError(
            f"unknown horizon {label!r}; configured: {[h.label for h in self.horizons]}"
        )

    def horizon_for_bars(self, bars: int) -> Horizon | None:
        for item in self.horizons:
            if item.bars == int(bars):
                return item
        return None

    def config_hash(self) -> str:
        payload = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": [[h.label, h.bars] for h in self.horizons],
            "primary_horizon": self.primary_horizon,
            "data": self.data,
            "labels": self.labels,
            "features": self.features,
            "trend": self.trend,
            "stages": self.stages,
            "risk_bands": [list(band) for band in self.risk_bands],
            "models": self.models,
            "enabled_models": list(self.enabled_models),
            "calibration": self.calibration,
            "walk_forward": self.walk_forward,
            "evaluation": self.evaluation,
        }
        blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def ledger_path(self) -> Path:
        return self.artifacts_dir / self.ledger_file

    def outcomes_path(self) -> Path:
        return self.artifacts_dir / self.outcomes_file

    def experiments_dir(self) -> Path:
        return self.artifacts_dir / self.experiments_subdir

    def risk_class(self, probability: float) -> str:
        percent = float(probability) * 100.0
        for upper, label in self.risk_bands:
            if percent <= upper:
                return label
        return self.risk_bands[-1][1]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": {h.label: h.bars for h in self.horizons},
            "primary_horizon": self.primary_horizon,
            "data": dict(self.data),
            "labels": dict(self.labels),
            "features": dict(self.features),
            "trend": dict(self.trend),
            "stages": dict(self.stages),
            "risk_bands": [list(band) for band in self.risk_bands],
            "models": {k: dict(v) for k, v in self.models.items()},
            "enabled_models": list(self.enabled_models),
            "calibration": self.calibration,
            "walk_forward": dict(self.walk_forward),
            "evaluation": dict(self.evaluation),
            "api": dict(self.api),
            "artifacts_dir": str(self.artifacts_dir),
        }


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------
def _as_int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be an integer, got {value!r}"
        )
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be an integer, got {value!r}"
        ) from None
    if isinstance(value, float) and not float(value).is_integer():
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be a whole number, got {value!r}"
        )
    if minimum is not None and out < minimum:
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be >= {minimum}, got {out}"
        )
    return out


def _as_float(
    value: Any,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be numeric, got {value!r}"
        ) from None
    if not (out == out) or out in (float("inf"), float("-inf")):
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be finite, got {value!r}"
        )
    if minimum is not None and out < minimum:
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be >= {minimum}, got {out}"
        )
    if maximum is not None and out > maximum:
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be <= {maximum}, got {out}"
        )
    return out


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false", "yes", "no"}:
        return value.strip().lower() in {"true", "yes"}
    raise TrendReversalConfigError(
        f"trend_reversal.{name} must be true/false, got {value!r}"
    )


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TrendReversalConfigError(
            f"trend_reversal.{name} must be a mapping, got {type(value).__name__}"
        )
    return dict(value)


def _optional_int(value: Any, name: str, minimum: int = 1) -> int | None:
    return None if value in (None, 0, "null", "none", "") else _as_int(value, name, minimum)


def _bar_minutes(timeframe: str) -> int:
    import pandas as pd

    from ..data_loader import freq_to_timedelta

    try:
        delta = freq_to_timedelta(str(timeframe))
    except Exception as exc:  # pragma: no cover - bad alias
        raise TrendReversalConfigError(
            f"trend_reversal.timeframe {timeframe!r} is not a pandas frequency: {exc}"
        ) from exc
    minutes = int(delta / pd.Timedelta(minutes=1))
    if minutes <= 0:
        raise TrendReversalConfigError(
            f"trend_reversal.timeframe {timeframe!r} resolves to {minutes} minutes"
        )
    return minutes


def _deep_fill(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in base.items()}
    for key, value in (override or {}).items():
        if isinstance(out.get(key), Mapping) and isinstance(value, Mapping):
            out[key] = _deep_fill(out[key], value)
        else:
            out[key] = value
    return out


DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "symbol": "BTCUSDT",
    "timeframe": "15m",
    "horizons_bars": {"1h": 4, "3h": 12, "6h": 24, "12h": 48, "24h": 96},
    "primary_horizon": "6h",
    "data": {
        "require_regular_spacing": True,
        "max_gap_bars": 4,
        "min_history_bars": 1000,
    },
    "labels": {
        # A pullback is not a reversal.  A structural break must clear an ATR
        # noise band before it is accepted, and nearby breaks are clustered.
        "swing_left": 3,
        "swing_right": 3,
        "min_swing_atr": 0.40,
        "noise_atr": 1.20,
        "displacement_atr": 0.60,
        "cluster_bars": 12,
        "require_structure": True,
    },
    "features": {
        "ema_fast": 20,
        "ema_slow": 50,
        "ema_long": 200,
        "atr_period": 14,
        "adx_period": 14,
        "rsi_period": 14,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
        "stoch_period": 14,
        "stoch_smooth": 3,
        "mfi_period": 14,
        "bb_window": 20,
        "bb_std": 2.0,
        "volume_window": 24,
        "divergence_lookback": 48,
        "vol_windows": [4, 12, 24, 48, 96],
    },
    "trend": {
        "adx_threshold": 20.0,
        "ema_separation_bps": 5.0,
        "sideways_atr_band": 0.60,
    },
    "stages": {
        "weakening_prob": 0.20,
        "potential_prob": 0.40,
        "confirmed_prob": 0.60,
    },
    "risk_bands": [
        [20, "Very Low"],
        [40, "Low"],
        [60, "Moderate"],
        [80, "High"],
        [100, "Very High"],
    ],
    "models": {
        "logistic_regression": {
            "enabled": True,
            "C": 1.0,
            "max_iter": 2000,
        },
        "lightgbm": {
            "enabled": True,
            "n_estimators": 250,
            "learning_rate": 0.04,
            "num_leaves": 15,
            "min_child_samples": 40,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "early_stopping_rounds": 30,
            "random_state": 42,
        },
        "xgboost": {
            "enabled": True,
            "n_estimators": 250,
            "learning_rate": 0.04,
            "max_depth": 4,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "early_stopping_rounds": 30,
            "random_state": 42,
        },
        "random_forest": {
            "enabled": True,
            "n_estimators": 250,
            "min_samples_leaf": 20,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": 1,
        },
    },
    "calibration": "platt",  # platt | isotonic | none
    "walk_forward": {
        "initial_train_bars": 8000,
        "min_train_bars": 1500,
        "train_window": "expanding",  # expanding | rolling
        "max_train_bars": None,
        "refit_every_bars": 4032,
        "forecast_every_bars": 48,
        "validation_fraction": 0.15,
        "warmup_bars": 250,
        "purge_bars": None,  # default: max horizon bars
        "embargo_bars": 4,
        "max_origins": 300,
        "trends": list(TREND_CLASSES),
    },
    "evaluation": {
        "min_samples": 20,
        "warning_probability": 0.40,
        "bootstrap_reps": 200,
        "bootstrap_block_bars": 24,
        "seed": 42,
    },
    "api": {"default_horizon": "6h", "max_age_bars": 8},
    "artifacts": {
        "dir": "outputs/trend_reversal",
        "ledger_file": "predictions.parquet",
        "outcomes_file": "outcomes.parquet",
        "experiments_subdir": "experiments",
    },
    "runtime": {"max_seconds": 3600, "on_model_failure": "continue"},
}


def settings_from_config(cfg: Config | None = None) -> TrendReversalSettings:
    """Resolve and validate the ``trend_reversal`` block."""
    if cfg is None:
        cfg = load_config()
    raw = cfg.section("trend_reversal") if hasattr(cfg, "section") else {}
    block = _deep_fill(DEFAULTS, dict(raw or {}))

    enabled = _as_bool(block.get("enabled", True), "enabled")
    symbol = str(block.get("symbol") or "BTCUSDT").strip()
    timeframe = str(block.get("timeframe") or "15m").strip()
    bar_minutes = _bar_minutes(timeframe)

    horizons_raw = block.get("horizons_bars")
    if not isinstance(horizons_raw, Mapping) or not horizons_raw:
        raise TrendReversalConfigError(
            "trend_reversal.horizons_bars must be a non-empty mapping of label -> bars"
        )
    horizons: List[Horizon] = []
    seen_labels: set[str] = set()
    seen_bars: set[int] = set()
    for label, bars in horizons_raw.items():
        label = str(label).strip()
        if not label or label in seen_labels:
            raise TrendReversalConfigError(
                f"trend_reversal.horizons_bars has an empty or duplicate label {label!r}"
            )
        hbars = _as_int(bars, f"horizons_bars.{label}", 1)
        if hbars in seen_bars:
            raise TrendReversalConfigError(
                f"trend_reversal.horizons_bars maps two labels to {hbars} bars"
            )
        seen_labels.add(label)
        seen_bars.add(hbars)
        horizons.append(Horizon(label=label, bars=hbars, bar_minutes=bar_minutes))
    horizons.sort(key=lambda h: h.bars)

    primary = str(block.get("primary_horizon") or "6h")
    if primary not in seen_labels:
        raise TrendReversalConfigError(
            f"trend_reversal.primary_horizon {primary!r} is not one of {sorted(seen_labels)}"
        )

    data = _mapping(block.get("data"), "data")
    labels = _mapping(block.get("labels"), "labels")
    features = _mapping(block.get("features"), "features")
    trend = _mapping(block.get("trend"), "trend")
    stages = _mapping(block.get("stages"), "stages")
    models_raw = _mapping(block.get("models"), "models")
    wf = _mapping(block.get("walk_forward"), "walk_forward")
    evaluation = _mapping(block.get("evaluation"), "evaluation")
    api = _mapping(block.get("api"), "api")
    runtime = _mapping(block.get("runtime"), "runtime")
    artifacts = _mapping(block.get("artifacts"), "artifacts")

    data["require_regular_spacing"] = _as_bool(
        data.get("require_regular_spacing", True), "data.require_regular_spacing"
    )
    data["max_gap_bars"] = _as_int(data.get("max_gap_bars"), "data.max_gap_bars", 1)
    data["min_history_bars"] = _as_int(
        data.get("min_history_bars"), "data.min_history_bars", 2
    )

    for name in ("swing_left", "swing_right", "cluster_bars"):
        labels[name] = _as_int(labels.get(name), f"labels.{name}", 1)
    for name in ("min_swing_atr", "noise_atr", "displacement_atr"):
        labels[name] = _as_float(labels.get(name), f"labels.{name}", 0.0)
    labels["require_structure"] = _as_bool(
        labels.get("require_structure", True), "labels.require_structure"
    )

    for name in (
        "ema_fast",
        "ema_slow",
        "ema_long",
        "atr_period",
        "adx_period",
        "rsi_period",
        "macd_fast",
        "macd_slow",
        "macd_signal",
        "stoch_period",
        "stoch_smooth",
        "mfi_period",
        "bb_window",
        "volume_window",
        "divergence_lookback",
    ):
        features[name] = _as_int(features.get(name), f"features.{name}", 2)
    features["bb_std"] = _as_float(features.get("bb_std"), "features.bb_std", 0.1)
    if not features["ema_fast"] < features["ema_slow"] < features["ema_long"]:
        raise TrendReversalConfigError(
            "trend_reversal.features requires ema_fast < ema_slow < ema_long"
        )
    if not features["macd_fast"] < features["macd_slow"]:
        raise TrendReversalConfigError(
            "trend_reversal.features requires macd_fast < macd_slow"
        )
    vol_windows = features.get("vol_windows")
    if not isinstance(vol_windows, Sequence) or isinstance(vol_windows, (str, bytes)):
        raise TrendReversalConfigError(
            "trend_reversal.features.vol_windows must be a list of bar counts"
        )
    features["vol_windows"] = sorted(
        {_as_int(w, "features.vol_windows", 1) for w in vol_windows}
    )

    for name in ("adx_threshold", "ema_separation_bps", "sideways_atr_band"):
        trend[name] = _as_float(trend.get(name), f"trend.{name}", 0.0)
    for name in ("weakening_prob", "potential_prob", "confirmed_prob"):
        stages[name] = _as_float(stages.get(name), f"stages.{name}", 0.0, 1.0)
    if not (stages["weakening_prob"] < stages["potential_prob"] < stages["confirmed_prob"]):
        raise TrendReversalConfigError(
            "trend_reversal.stages requires weakening_prob < potential_prob < confirmed_prob"
        )

    bands_raw = block.get("risk_bands")
    if not isinstance(bands_raw, Sequence) or isinstance(bands_raw, (str, bytes)):
        raise TrendReversalConfigError("trend_reversal.risk_bands must be a list")
    bands: List[Tuple[float, str]] = []
    previous = 0.0
    for row in bands_raw:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise TrendReversalConfigError(
                "trend_reversal.risk_bands entries must be [upper_percent, label]"
            )
        upper = _as_float(row[0], "risk_bands.upper", previous + 1e-9, 100.0)
        bands.append((upper, str(row[1])))
        previous = upper
    if not bands or bands[-1][0] < 100.0:
        raise TrendReversalConfigError(
            "trend_reversal.risk_bands must end with an upper bound of 100"
        )

    models: Dict[str, Dict[str, Any]] = {}
    enabled_models: List[str] = []
    for model_id in MODEL_ORDER:
        merged = _deep_fill(DEFAULTS["models"].get(model_id, {}), models_raw.get(model_id, {}))
        merged["enabled"] = _as_bool(
            merged.get("enabled", False), f"models.{model_id}.enabled"
        )
        if merged["enabled"]:
            for name in (
                "n_estimators",
                "num_leaves",
                "min_child_samples",
                "early_stopping_rounds",
                "max_depth",
                "min_child_weight",
                "min_samples_leaf",
                "max_iter",
            ):
                if name in merged:
                    merged[name] = _as_int(merged[name], f"models.{model_id}.{name}", 1)
            for name in (
                "learning_rate",
                "subsample",
                "colsample_bytree",
                "reg_lambda",
                "C",
            ):
                if name in merged:
                    merged[name] = _as_float(merged[name], f"models.{model_id}.{name}", 0.0)
        models[model_id] = merged
        if merged["enabled"]:
            enabled_models.append(model_id)
    if not enabled_models:
        raise TrendReversalConfigError(
            "trend_reversal.models enables no model; at least one classifier is required"
        )

    calibration = str(block.get("calibration") or "platt").lower()
    if calibration not in {"platt", "isotonic", "none"}:
        raise TrendReversalConfigError(
            "trend_reversal.calibration must be platt/isotonic/none"
        )

    for name in ("initial_train_bars", "min_train_bars", "forecast_every_bars"):
        wf[name] = _as_int(wf.get(name), f"walk_forward.{name}", 1)
    if wf["min_train_bars"] > wf["initial_train_bars"]:
        raise TrendReversalConfigError(
            "trend_reversal.walk_forward.min_train_bars must be <= initial_train_bars"
        )
    wf["refit_every_bars"] = _optional_int(
        wf.get("refit_every_bars"), "walk_forward.refit_every_bars"
    )
    wf["max_train_bars"] = _optional_int(
        wf.get("max_train_bars"), "walk_forward.max_train_bars"
    )
    wf["max_origins"] = _optional_int(wf.get("max_origins"), "walk_forward.max_origins")
    if str(wf.get("train_window", "expanding")) not in {"expanding", "rolling"}:
        raise TrendReversalConfigError(
            "trend_reversal.walk_forward.train_window must be 'expanding' or 'rolling'"
        )
    if wf["train_window"] == "rolling" and wf["max_train_bars"] is None:
        raise TrendReversalConfigError(
            "trend_reversal.walk_forward.max_train_bars is required for a rolling window"
        )
    wf["validation_fraction"] = _as_float(
        wf.get("validation_fraction"), "walk_forward.validation_fraction", 0.05, 0.5
    )
    wf["warmup_bars"] = _as_int(wf.get("warmup_bars"), "walk_forward.warmup_bars", 1)
    wf["embargo_bars"] = _as_int(wf.get("embargo_bars"), "walk_forward.embargo_bars", 0)
    wf["purge_bars"] = _optional_int(wf.get("purge_bars"), "walk_forward.purge_bars")
    trends_raw = wf.get("trends")
    if not isinstance(trends_raw, Sequence) or isinstance(trends_raw, (str, bytes)):
        raise TrendReversalConfigError("trend_reversal.walk_forward.trends must be a list")
    trends: List[str] = []
    for value in trends_raw:
        name = str(value)
        if name not in TREND_CLASSES:
            raise TrendReversalConfigError(
                f"trend_reversal.walk_forward.trends contains {name!r}; "
                f"allowed: {list(TREND_CLASSES)}"
            )
        if name not in trends:
            trends.append(name)
    if not trends:
        raise TrendReversalConfigError("trend_reversal.walk_forward.trends must not be empty")
    wf["trends"] = trends

    for name in ("min_samples", "bootstrap_reps", "bootstrap_block_bars", "seed"):
        evaluation[name] = _as_int(evaluation.get(name), f"evaluation.{name}", 1)
    evaluation["warning_probability"] = _as_float(
        evaluation.get("warning_probability"),
        "evaluation.warning_probability",
        0.0,
        1.0,
    )

    _as_float(runtime.get("max_seconds"), "runtime.max_seconds", 1.0)
    policy = str(runtime.get("on_model_failure") or "continue").lower()
    if policy not in {"continue", "fail"}:
        raise TrendReversalConfigError(
            "trend_reversal.runtime.on_model_failure must be 'continue' or 'fail'"
        )
    runtime["on_model_failure"] = policy

    artifacts_dir_raw = os.environ.get(
        "QUANTNET_TREND_REVERSAL_DIR",
        str(artifacts.get("dir") or "outputs/trend_reversal"),
    )
    artifacts_dir = Path(resolve_path(artifacts_dir_raw))

    api_horizon = str(api.get("default_horizon") or primary)
    if api_horizon not in seen_labels:
        raise TrendReversalConfigError(
            f"trend_reversal.api.default_horizon {api_horizon!r} is not configured"
        )
    api["default_horizon"] = api_horizon
    api["max_age_bars"] = _as_int(api.get("max_age_bars"), "api.max_age_bars", 1)

    return TrendReversalSettings(
        symbol=symbol,
        timeframe=timeframe,
        bar_minutes=bar_minutes,
        horizons=tuple(horizons),
        primary_horizon=primary,
        data=data,
        labels=labels,
        features=features,
        trend=trend,
        stages=stages,
        risk_bands=tuple(bands),
        models=models,
        enabled_models=tuple(enabled_models),
        calibration=calibration,
        walk_forward=wf,
        evaluation=evaluation,
        api=api,
        runtime=runtime,
        artifacts_dir=artifacts_dir,
        ledger_file=str(artifacts.get("ledger_file") or "predictions.parquet"),
        outcomes_file=str(artifacts.get("outcomes_file") or "outcomes.parquet"),
        experiments_subdir=str(artifacts.get("experiments_subdir") or "experiments"),
        raw={**block, "_enabled": bool(enabled)},
    )


def settings_are_enabled(settings: TrendReversalSettings) -> bool:
    return bool(settings.raw.get("_enabled", True))


def model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


def horizon_catalog(settings: TrendReversalSettings) -> Dict[str, int]:
    return {h.label: h.bars for h in settings.horizons}
