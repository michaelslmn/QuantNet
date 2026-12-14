"""Configuration for the trend-strength intelligence subsystem.

Everything is driven by the ``trend_intelligence:`` block in
``config/default.yaml``.  This module never writes that file.  It resolves the
block once into typed values, validates every field with an error that names it,
and records a stable hash so a prediction's provenance can be audited.

Units and conventions
---------------------
* Bars are 15-minute candles by default; a row stamped ``T`` is the candle that
  closed at ``T``.
* The trend score is a **unitless 0-100 index**, not a probability and not a
  return.  It is a weighted average of bounded, dimensionless components.
* Direction (``BULL`` / ``BEAR`` / ``NEUTRAL``) is a separate variable from
  strength.  A strong bearish market therefore cannot be reported as bullish.
* Probabilities are in ``[0, 1]``.  Only the three mutually exclusive strength
  events (strengthening / weakening / stable) are required to sum to one.
* Horizons are defined in bars and converted to hours using ``bar_minutes``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..config import Config, load_config, resolve_path

MODEL_ORDER: Tuple[str, ...] = (
    "persistence",
    "lightgbm",
    "xgboost",
    "catboost",
    "lightgbm_regime",
    "tcn",
    "lstm",
)

MODEL_LABELS: Dict[str, str] = {
    "persistence": "Persistence / Markov baseline",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "lightgbm_regime": "LightGBM + causal HMM",
    "tcn": "TCN (optional)",
    "lstm": "LSTM (optional)",
}

DIRECTION_LABELS: Tuple[str, ...] = ("BEAR", "NEUTRAL", "BULL")
STRENGTH_EVENTS: Tuple[str, ...] = ("strengthening", "stable", "weakening")

DEFAULT_CATEGORIES: Tuple[str, ...] = (
    "Very Weak",
    "Weak",
    "Moderate",
    "Strong",
    "Very Strong",
)


class TrendConfigError(ValueError):
    """A malformed ``trend_intelligence`` block, with the field named."""


@dataclass(frozen=True)
class Horizon:
    label: str
    bars: int

    @property
    def hours(self) -> float:
        return float(self.bars) * 0.25


@dataclass
class TrendSettings:
    symbol: str
    timeframe: str
    bar_minutes: int
    horizons: Tuple[Horizon, ...]
    primary_horizon: str

    require_regular_spacing: bool
    max_gap_bars: int
    min_history_bars: int

    indicators: Dict[str, Any]
    score: Dict[str, Any]
    classification: Dict[str, Any]
    targets: Dict[str, Any]
    regime: Dict[str, Any]
    walk_forward: Dict[str, Any]
    evaluation: Dict[str, Any]
    models: Dict[str, Dict[str, Any]]
    enabled_models: Tuple[str, ...]
    api: Dict[str, Any]

    artifacts_dir: Path
    ledger_file: str
    outcomes_file: str
    experiments_subdir: str

    runtime: Dict[str, Any]
    raw: Dict[str, Any] = field(default_factory=dict)

    # -- convenience -----------------------------------------------------------
    @property
    def horizon_bars(self) -> Dict[str, int]:
        return {h.label: h.bars for h in self.horizons}

    @property
    def max_horizon_bars(self) -> int:
        return max(h.bars for h in self.horizons)

    @property
    def primary_bars(self) -> int:
        return self.horizon_bars[self.primary_horizon]

    @property
    def categories(self) -> Tuple[str, ...]:
        return tuple(self.classification.get("categories", DEFAULT_CATEGORIES))

    def horizon(self, label: str) -> Horizon:
        for h in self.horizons:
            if h.label == str(label):
                return h
        raise KeyError(
            f"unknown horizon {label!r}; configured: {[h.label for h in self.horizons]}"
        )

    def horizon_for_bars(self, bars: int) -> Optional[Horizon]:
        for h in self.horizons:
            if h.bars == int(bars):
                return h
        return None

    def config_hash(self) -> str:
        payload = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": [[h.label, h.bars] for h in self.horizons],
            "primary_horizon": self.primary_horizon,
            "indicators": self.indicators,
            "score": self.score,
            "classification": self.classification,
            "targets": self.targets,
            "regime": self.regime,
            "walk_forward": self.walk_forward,
            "evaluation": self.evaluation,
            "models": self.models,
            "enabled_models": list(self.enabled_models),
        }
        blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def ledger_path(self) -> Path:
        return self.artifacts_dir / self.ledger_file

    def outcomes_path(self) -> Path:
        return self.artifacts_dir / self.outcomes_file

    def experiments_dir(self) -> Path:
        return self.artifacts_dir / self.experiments_subdir

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": {h.label: h.bars for h in self.horizons},
            "primary_horizon": self.primary_horizon,
            "indicators": dict(self.indicators),
            "score": dict(self.score),
            "classification": dict(self.classification),
            "targets": dict(self.targets),
            "regime": dict(self.regime),
            "walk_forward": dict(self.walk_forward),
            "evaluation": dict(self.evaluation),
            "models": {k: dict(v) for k, v in self.models.items()},
            "enabled_models": list(self.enabled_models),
            "artifacts_dir": str(self.artifacts_dir),
            "api": dict(self.api),
        }


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------
def _as_int(value: Any, name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TrendConfigError(f"trend_intelligence.{name} must be an integer, got {value!r}")
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise TrendConfigError(f"trend_intelligence.{name} must be an integer, got {value!r}") from None
    if isinstance(value, float) and not float(value).is_integer():
        raise TrendConfigError(f"trend_intelligence.{name} must be a whole number, got {value!r}")
    if minimum is not None and out < minimum:
        raise TrendConfigError(f"trend_intelligence.{name} must be >= {minimum}, got {out}")
    return out


def _as_float(value: Any, name: str, *, minimum: Optional[float] = None, maximum: Optional[float] = None) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise TrendConfigError(f"trend_intelligence.{name} must be numeric, got {value!r}") from None
    if not (out == out) or out in (float("inf"), float("-inf")):
        raise TrendConfigError(f"trend_intelligence.{name} must be finite, got {value!r}")
    if minimum is not None and out < minimum:
        raise TrendConfigError(f"trend_intelligence.{name} must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise TrendConfigError(f"trend_intelligence.{name} must be <= {maximum}, got {out}")
    return out


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false", "yes", "no"}:
        return value.strip().lower() in {"true", "yes"}
    raise TrendConfigError(f"trend_intelligence.{name} must be true/false, got {value!r}")


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TrendConfigError(
            f"trend_intelligence.{name} must be a mapping, got {type(value).__name__}"
        )
    return dict(value)


def _bar_minutes(timeframe: str) -> int:
    import pandas as pd

    from ..data_loader import freq_to_timedelta

    try:
        delta = freq_to_timedelta(str(timeframe))
    except Exception as exc:  # pragma: no cover - bad alias
        raise TrendConfigError(
            f"trend_intelligence.timeframe {timeframe!r} is not a pandas frequency: {exc}"
        ) from exc
    minutes = int(delta / pd.Timedelta(minutes=1))
    if minutes <= 0:
        raise TrendConfigError(
            f"trend_intelligence.timeframe {timeframe!r} resolves to {minutes} minutes"
        )
    return minutes


def _deep_fill(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in base.items()}
    for key, value in (override or {}).items():
        if isinstance(out.get(key), Mapping) and isinstance(value, Mapping):
            out[key] = _deep_fill(out[key], value)  # type: ignore[arg-type]
        else:
            out[key] = value
    return out


DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "symbol": "BTCUSDT",
    "timeframe": "15m",
    "horizons_bars": {"1h": 4, "3h": 12, "6h": 24, "12h": 48, "24h": 96},
    "primary_horizon": "6h",
    "data": {"require_regular_spacing": True, "max_gap_bars": 4, "min_history_bars": 512},
    "indicators": {
        "adx_period": 14,
        "adxr_period": 14,
        "aroon_period": 25,
        "efficiency_window": 20,
        "choppiness_period": 14,
        "ema_fast": 20,
        "ema_slow": 50,
        "slope_lookback": 8,
        "r2_window": 48,
        "persistence_window": 24,
        "displacement_window": 24,
        "atr_period": 14,
    },
    "score": {
        "weights": {
            "adx": 0.14,
            "adxr": 0.10,
            "aroon": 0.10,
            "efficiency": 0.16,
            "choppiness": 0.10,
            "ema_separation": 0.10,
            "slope_atr": 0.10,
            "r_squared": 0.08,
            "persistence": 0.06,
            "directional_movement": 0.03,
            "displacement": 0.03,
        },
        "adx_full_scale": 50.0,
        "adxr_full_scale": 50.0,
        "ema_separation_scale": 0.01,
        "slope_atr_scale": 0.15,
        "displacement_scale": 1.5,
        "neutral_band": 0.15,
        "direction_weights": {
            "ema_separation": 0.30,
            "slope_atr": 0.25,
            "directional_movement": 0.20,
            "aroon": 0.15,
            "displacement": 0.10,
        },
    },
    "classification": {
        "categories": list(DEFAULT_CATEGORIES),
        "thresholds": [20.0, 40.0, 60.0, 80.0],
        "calibrate_on_training": True,
        "calibration_quantiles": [0.2, 0.4, 0.6, 0.8],
        "refit_thresholds": False,
        "strong_categories": ["Strong", "Very Strong"],
    },
    "targets": {
        "strength_change_threshold": 5.0,
        "material_change_threshold": 10.0,
        "ranging_category": "Very Weak",
        "persistence_threshold": 60.0,
    },
    "regime": {
        "enabled": True,
        "n_components": 4,
        "covariance_type": "diag",
        "n_iter": 100,
        "n_init": 2,
        "burnin_bars": 2000,
        "refit_every_bars": None,
    },
    "models": {
        "persistence": {"enabled": True},
        "lightgbm": {
            "enabled": True,
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        "xgboost": {
            "enabled": True,
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "min_child_weight": 5,
        },
        "catboost": {
            "enabled": True,
            "iterations": 250,
            "depth": 4,
            "learning_rate": 0.05,
            "l2_leaf_reg": 3.0,
        },
        "lightgbm_regime": {"enabled": True},
        "tcn": {
            "enabled": False,
            "seq_len": 32,
            "channels": 16,
            "kernel_size": 3,
            "dilations": [1, 2, 4],
            "epochs": 30,
            "batch_size": 256,
            "learning_rate": 1e-3,
            "patience": 5,
        },
        "lstm": {
            "enabled": False,
            "seq_len": 32,
            "hidden": 32,
            "layers": 1,
            "epochs": 30,
            "batch_size": 256,
            "learning_rate": 1e-3,
            "patience": 5,
        },
    },
    "walk_forward": {
        "initial_train_bars": 8000,
        "min_train_bars": 3000,
        "train_window": "expanding",
        "max_train_bars": None,
        "refit_every_bars": 2688,
        "forecast_every_bars": 4,
        "max_origins": 4000,
        "warmup_bars": 512,
        "calibration_fraction": 0.2,
        "min_calibration_rows": 300,
    },
    "evaluation": {
        "min_samples": 100,
        "bootstrap_reps": 500,
        "bootstrap_block_bars": 24,
        "seed": 42,
        "period_bins": 3,
        "reliability_bins": 10,
        "material_score_improvement": 0.5,
        "material_brier_improvement": 0.005,
        "cost_bps": 5.0,
        "slippage_bps": 1.0,
        "strong_probability": 0.5,
    },
    "api": {"default_horizon": "6h", "max_age_bars": 8},
    "artifacts": {
        "dir": "outputs/trend_intelligence",
        "ledger_file": "predictions.parquet",
        "outcomes_file": "outcomes.parquet",
        "experiments_subdir": "experiments",
    },
    "runtime": {"max_seconds": 2400, "on_model_failure": "continue"},
}


def settings_from_config(cfg: Optional[Config] = None) -> TrendSettings:
    """Resolve and validate the ``trend_intelligence`` block."""
    if cfg is None:
        cfg = load_config()
    raw = cfg.section("trend_intelligence") if hasattr(cfg, "section") else {}
    block = _deep_fill(DEFAULTS, dict(raw or {}))

    enabled = _as_bool(block.get("enabled", True), "enabled")
    symbol = str(block.get("symbol") or "BTCUSDT").strip()
    timeframe = str(block.get("timeframe") or "15m").strip()
    bar_minutes = _bar_minutes(timeframe)

    horizons_raw = block.get("horizons_bars")
    if not isinstance(horizons_raw, Mapping) or not horizons_raw:
        raise TrendConfigError(
            "trend_intelligence.horizons_bars must be a non-empty mapping of label -> bars"
        )
    horizons: List[Horizon] = []
    seen_labels: set[str] = set()
    seen_bars: set[int] = set()
    for label, bars in horizons_raw.items():
        label = str(label).strip()
        if not label:
            raise TrendConfigError("trend_intelligence.horizons_bars has an empty label")
        if label in seen_labels:
            raise TrendConfigError(f"trend_intelligence.horizons_bars has duplicate label {label!r}")
        hbars = _as_int(bars, f"horizons_bars.{label}", minimum=1)
        if hbars in seen_bars:
            raise TrendConfigError(
                f"trend_intelligence.horizons_bars maps two labels to {hbars} bars"
            )
        seen_labels.add(label)
        seen_bars.add(hbars)
        horizons.append(Horizon(label=label, bars=hbars))
    horizons.sort(key=lambda h: h.bars)

    primary = str(block.get("primary_horizon") or "6h")
    if primary not in seen_labels:
        raise TrendConfigError(
            f"trend_intelligence.primary_horizon {primary!r} is not one of {sorted(seen_labels)}"
        )

    data_cfg = _mapping(block.get("data"), "data")
    indicators = _mapping(block.get("indicators"), "indicators")
    score_cfg = _mapping(block.get("score"), "score")
    classification = _mapping(block.get("classification"), "classification")
    targets_cfg = _mapping(block.get("targets"), "targets")
    regime = _mapping(block.get("regime"), "regime")
    wf_cfg = _mapping(block.get("walk_forward"), "walk_forward")
    eval_cfg = _mapping(block.get("evaluation"), "evaluation")
    models_raw = _mapping(block.get("models"), "models")
    artifacts = _mapping(block.get("artifacts"), "artifacts")
    api = _mapping(block.get("api"), "api")
    runtime = _mapping(block.get("runtime"), "runtime")

    # -- indicators ------------------------------------------------------------
    for name in (
        "adx_period",
        "adxr_period",
        "aroon_period",
        "efficiency_window",
        "choppiness_period",
        "ema_fast",
        "ema_slow",
        "slope_lookback",
        "r2_window",
        "persistence_window",
        "displacement_window",
        "atr_period",
    ):
        indicators[name] = _as_int(indicators.get(name), f"indicators.{name}", minimum=2)
    if indicators["ema_fast"] >= indicators["ema_slow"]:
        raise TrendConfigError(
            "trend_intelligence.indicators.ema_fast must be < indicators.ema_slow, got "
            f"{indicators['ema_fast']} and {indicators['ema_slow']}"
        )

    # -- score -----------------------------------------------------------------
    weights = _mapping(score_cfg.get("weights"), "score.weights")
    required_components = {
        "adx",
        "adxr",
        "aroon",
        "efficiency",
        "choppiness",
        "ema_separation",
        "slope_atr",
        "r_squared",
        "persistence",
        "directional_movement",
        "displacement",
    }
    missing = required_components.difference(weights)
    if missing:
        raise TrendConfigError(
            f"trend_intelligence.score.weights is missing components: {sorted(missing)}"
        )
    clean_weights: Dict[str, float] = {}
    for key, value in weights.items():
        weight = _as_float(value, f"score.weights.{key}", minimum=0.0)
        if key in required_components:
            clean_weights[key] = weight
    total = sum(clean_weights.values())
    if total <= 0:
        raise TrendConfigError("trend_intelligence.score.weights must sum to > 0")
    clean_weights = {k: v / total for k, v in clean_weights.items()}
    score_cfg["weights"] = clean_weights

    direction_weights = _mapping(score_cfg.get("direction_weights"), "score.direction_weights")
    dir_required = {"ema_separation", "slope_atr", "directional_movement", "aroon", "displacement"}
    dir_missing = dir_required.difference(direction_weights)
    if dir_missing:
        raise TrendConfigError(
            "trend_intelligence.score.direction_weights is missing components: "
            f"{sorted(dir_missing)}"
        )
    clean_dir = {
        k: _as_float(direction_weights.get(k), f"score.direction_weights.{k}", minimum=0.0)
        for k in dir_required
    }
    dir_total = sum(clean_dir.values())
    if dir_total <= 0:
        raise TrendConfigError("trend_intelligence.score.direction_weights must sum to > 0")
    score_cfg["direction_weights"] = {k: v / dir_total for k, v in clean_dir.items()}
    for name in (
        "adx_full_scale",
        "adxr_full_scale",
        "ema_separation_scale",
        "slope_atr_scale",
        "displacement_scale",
    ):
        score_cfg[name] = _as_float(score_cfg.get(name), f"score.{name}", minimum=1e-9)
    score_cfg["neutral_band"] = _as_float(
        score_cfg.get("neutral_band"), "score.neutral_band", minimum=0.0, maximum=1.0
    )

    # -- classification --------------------------------------------------------
    categories = classification.get("categories")
    if not isinstance(categories, Sequence) or isinstance(categories, (str, bytes)):
        raise TrendConfigError("trend_intelligence.classification.categories must be a list")
    categories = [str(c).strip() for c in categories]
    if len(categories) < 2 or any(not c for c in categories):
        raise TrendConfigError(
            "trend_intelligence.classification.categories needs at least two non-empty names"
        )
    if len(set(categories)) != len(categories):
        raise TrendConfigError("trend_intelligence.classification.categories contains duplicates")
    classification["categories"] = categories

    thresholds = classification.get("thresholds")
    if not isinstance(thresholds, Sequence) or isinstance(thresholds, (str, bytes)):
        raise TrendConfigError(
            "trend_intelligence.classification.thresholds must be a list of score cut points"
        )
    thresholds = [
        _as_float(t, f"classification.thresholds[{i}]", minimum=0.0, maximum=100.0)
        for i, t in enumerate(thresholds)
    ]
    if len(thresholds) != len(categories) - 1:
        raise TrendConfigError(
            "trend_intelligence.classification.thresholds must have exactly "
            f"{len(categories) - 1} values for {len(categories)} categories"
        )
    if any(a >= b for a, b in zip(thresholds, thresholds[1:])):
        raise TrendConfigError(
            "trend_intelligence.classification.thresholds must be strictly increasing"
        )
    classification["thresholds"] = thresholds

    quantiles = classification.get("calibration_quantiles")
    if not isinstance(quantiles, Sequence) or isinstance(quantiles, (str, bytes)):
        raise TrendConfigError(
            "trend_intelligence.classification.calibration_quantiles must be a list"
        )
    quantiles = [
        _as_float(q, f"classification.calibration_quantiles[{i}]", minimum=0.0, maximum=1.0)
        for i, q in enumerate(quantiles)
    ]
    if len(quantiles) != len(categories) - 1:
        raise TrendConfigError(
            "trend_intelligence.classification.calibration_quantiles must have "
            f"{len(categories) - 1} values"
        )
    if any(a >= b for a, b in zip(quantiles, quantiles[1:])):
        raise TrendConfigError(
            "trend_intelligence.classification.calibration_quantiles must increase"
        )
    classification["calibration_quantiles"] = quantiles
    classification["calibrate_on_training"] = _as_bool(
        classification.get("calibrate_on_training"), "classification.calibrate_on_training"
    )
    classification["refit_thresholds"] = _as_bool(
        classification.get("refit_thresholds"), "classification.refit_thresholds"
    )
    strong = classification.get("strong_categories")
    if not isinstance(strong, Sequence) or isinstance(strong, (str, bytes)):
        raise TrendConfigError(
            "trend_intelligence.classification.strong_categories must be a list"
        )
    strong = [str(s) for s in strong]
    unknown_strong = [s for s in strong if s not in categories]
    if unknown_strong:
        raise TrendConfigError(
            f"trend_intelligence.classification.strong_categories has unknown names: {unknown_strong}"
        )
    classification["strong_categories"] = strong

    # -- targets ---------------------------------------------------------------
    targets_cfg["strength_change_threshold"] = _as_float(
        targets_cfg.get("strength_change_threshold"),
        "targets.strength_change_threshold",
        minimum=0.0,
    )
    targets_cfg["material_change_threshold"] = _as_float(
        targets_cfg.get("material_change_threshold"),
        "targets.material_change_threshold",
        minimum=0.0,
    )
    if targets_cfg["material_change_threshold"] < targets_cfg["strength_change_threshold"]:
        raise TrendConfigError(
            "trend_intelligence.targets.material_change_threshold must be >= "
            "targets.strength_change_threshold"
        )
    ranging = str(targets_cfg.get("ranging_category") or "Very Weak")
    if ranging not in categories:
        raise TrendConfigError(
            f"trend_intelligence.targets.ranging_category {ranging!r} is not a configured category"
        )
    targets_cfg["ranging_category"] = ranging
    targets_cfg["persistence_threshold"] = _as_float(
        targets_cfg.get("persistence_threshold"),
        "targets.persistence_threshold",
        minimum=0.0,
        maximum=100.0,
    )

    # -- walk-forward ----------------------------------------------------------
    min_train = _as_int(wf_cfg.get("min_train_bars"), "walk_forward.min_train_bars", minimum=100)
    initial_train = _as_int(
        wf_cfg.get("initial_train_bars"), "walk_forward.initial_train_bars", minimum=100
    )
    if initial_train < min_train:
        raise TrendConfigError(
            f"trend_intelligence.walk_forward.initial_train_bars ({initial_train}) must be >= "
            f"min_train_bars ({min_train})"
        )
    refit = wf_cfg.get("refit_every_bars")
    if refit in (None, "", "null"):
        refit_every = None
    else:
        refit_every = _as_int(refit, "walk_forward.refit_every_bars", minimum=1)
    forecast_every = _as_int(
        wf_cfg.get("forecast_every_bars"), "walk_forward.forecast_every_bars", minimum=1
    )
    train_window = str(wf_cfg.get("train_window") or "expanding").lower()
    if train_window not in {"expanding", "fixed"}:
        raise TrendConfigError(
            "trend_intelligence.walk_forward.train_window must be 'expanding' or 'fixed'"
        )
    max_train = wf_cfg.get("max_train_bars")
    if max_train in (None, "", "null"):
        max_train_bars = None
    else:
        max_train_bars = _as_int(max_train, "walk_forward.max_train_bars", minimum=200)
        if train_window == "fixed" and max_train_bars is None:
            raise TrendConfigError(
                "trend_intelligence.walk_forward.train_window='fixed' requires max_train_bars"
            )
    calibration_fraction = _as_float(
        wf_cfg.get("calibration_fraction"),
        "walk_forward.calibration_fraction",
        minimum=0.0,
        maximum=0.5,
    )
    wf_cfg.update(
        {
            "refit_every_bars": refit_every,
            "forecast_every_bars": forecast_every,
            "train_window": train_window,
            "max_train_bars": max_train_bars,
            "calibration_fraction": calibration_fraction,
            "min_calibration_rows": _as_int(
                wf_cfg.get("min_calibration_rows"),
                "walk_forward.min_calibration_rows",
                minimum=50,
            ),
        }
    )

    warmup = _as_int(wf_cfg.get("warmup_bars"), "walk_forward.warmup_bars", minimum=2)
    feature_warmup = max(
        indicators["aroon_period"],
        indicators["r2_window"],
        indicators["choppiness_period"],
        indicators["ema_slow"],
        int(data_cfg.get("min_history_bars", 512)),
    )
    required = max(warmup, feature_warmup, min_train) + max(h.bars for h in horizons)
    if initial_train < required:
        raise TrendConfigError(
            f"trend_intelligence.walk_forward.initial_train_bars ({initial_train}) leaves no "
            f"usable training rows: warm-up ({max(warmup, feature_warmup, min_train)}) plus the "
            f"largest horizon ({max(h.bars for h in horizons)}) needs at least {required}"
        )

    # -- evaluation ------------------------------------------------------------
    eval_cfg["min_samples"] = _as_int(eval_cfg.get("min_samples"), "evaluation.min_samples", minimum=10)
    eval_cfg["bootstrap_reps"] = _as_int(
        eval_cfg.get("bootstrap_reps"), "evaluation.bootstrap_reps", minimum=0
    )
    eval_cfg["bootstrap_block_bars"] = _as_int(
        eval_cfg.get("bootstrap_block_bars"), "evaluation.bootstrap_block_bars", minimum=1
    )
    eval_cfg["seed"] = _as_int(eval_cfg.get("seed"), "evaluation.seed", minimum=0)
    eval_cfg["period_bins"] = _as_int(eval_cfg.get("period_bins"), "evaluation.period_bins", minimum=2)
    eval_cfg["reliability_bins"] = _as_int(
        eval_cfg.get("reliability_bins"), "evaluation.reliability_bins", minimum=3
    )
    for name in (
        "material_score_improvement",
        "material_brier_improvement",
        "cost_bps",
        "slippage_bps",
        "strong_probability",
    ):
        eval_cfg[name] = _as_float(eval_cfg.get(name), f"evaluation.{name}", minimum=0.0)
    if eval_cfg["strong_probability"] > 1.0:
        raise TrendConfigError("trend_intelligence.evaluation.strong_probability must be <= 1")

    # -- models ----------------------------------------------------------------
    models: Dict[str, Dict[str, Any]] = {}
    enabled_models: List[str] = []
    for model_id in MODEL_ORDER:
        base_defaults = DEFAULTS["models"].get(model_id, {})
        if model_id in {"lightgbm_regime"}:
            # The regime variant shares the LightGBM hyper-parameters unless overridden.
            merged = _deep_fill(
                {**DEFAULTS["models"]["lightgbm"], "enabled": True},
                models_raw.get(model_id, {}),
            )
        else:
            merged = _deep_fill(base_defaults, models_raw.get(model_id, {}))
        merged["enabled"] = _as_bool(merged.get("enabled", False), f"models.{model_id}.enabled")
        models[model_id] = merged
        if merged["enabled"]:
            enabled_models.append(model_id)
    if not enabled_models:
        raise TrendConfigError(
            "trend_intelligence.models enables no model; at least the persistence baseline "
            "must be on"
        )
    if "persistence" not in enabled_models:
        enabled_models.insert(0, "persistence")
        models["persistence"]["enabled"] = True

    for model_id in enabled_models:
        if model_id == "persistence":
            continue
        merged = models[model_id]
        if model_id in {"lightgbm", "lightgbm_regime"}:
            for name in ("n_estimators", "num_leaves", "min_child_samples"):
                _as_int(merged.get(name), f"models.{model_id}.{name}", minimum=1)
            for name in ("learning_rate", "subsample", "colsample_bytree", "reg_lambda"):
                _as_float(merged.get(name), f"models.{model_id}.{name}", minimum=0.0)
        elif model_id == "xgboost":
            for name in ("n_estimators", "max_depth", "min_child_weight"):
                _as_int(merged.get(name), f"models.{model_id}.{name}", minimum=1)
            for name in ("learning_rate", "subsample", "colsample_bytree", "reg_lambda"):
                _as_float(merged.get(name), f"models.{model_id}.{name}", minimum=0.0)
        elif model_id == "catboost":
            for name in ("iterations", "depth"):
                _as_int(merged.get(name), f"models.{model_id}.{name}", minimum=1)
            for name in ("learning_rate", "l2_leaf_reg"):
                _as_float(merged.get(name), f"models.{model_id}.{name}", minimum=0.0)
        elif model_id in {"tcn", "lstm"}:
            for name in ("seq_len", "epochs", "batch_size", "patience"):
                _as_int(merged.get(name), f"models.{model_id}.{name}", minimum=1)
            _as_float(
                merged.get("learning_rate", 1e-3),
                f"models.{model_id}.learning_rate",
                minimum=1e-9,
            )

    # -- runtime / artifacts ---------------------------------------------------
    _as_float(runtime.get("max_seconds"), "runtime.max_seconds", minimum=1.0)
    policy = str(runtime.get("on_model_failure") or "continue").lower()
    if policy not in {"continue", "fail"}:
        raise TrendConfigError(
            "trend_intelligence.runtime.on_model_failure must be 'continue' or 'fail'"
        )
    runtime["on_model_failure"] = policy

    artifacts_dir_raw = os.environ.get(
        "QUANTNET_TREND_DIR", str(artifacts.get("dir") or "outputs/trend_intelligence")
    )
    artifacts_dir = Path(resolve_path(artifacts_dir_raw))

    api_horizon = str(api.get("default_horizon") or primary)
    if api_horizon not in seen_labels:
        raise TrendConfigError(
            f"trend_intelligence.api.default_horizon {api_horizon!r} is not a configured horizon"
        )
    api["default_horizon"] = api_horizon
    api["max_age_bars"] = _as_int(api.get("max_age_bars"), "api.max_age_bars", minimum=1)

    settings = TrendSettings(
        symbol=symbol,
        timeframe=timeframe,
        bar_minutes=bar_minutes,
        horizons=tuple(horizons),
        primary_horizon=primary,
        require_regular_spacing=_as_bool(
            data_cfg.get("require_regular_spacing", True), "data.require_regular_spacing"
        ),
        max_gap_bars=_as_int(data_cfg.get("max_gap_bars", 4), "data.max_gap_bars", minimum=1),
        min_history_bars=_as_int(
            data_cfg.get("min_history_bars", 512), "data.min_history_bars", minimum=2
        ),
        indicators=indicators,
        score=score_cfg,
        classification=classification,
        targets=targets_cfg,
        regime=regime,
        walk_forward=wf_cfg,
        evaluation=eval_cfg,
        models=models,
        enabled_models=tuple(enabled_models),
        api=api,
        artifacts_dir=artifacts_dir,
        ledger_file=str(artifacts.get("ledger_file") or "predictions.parquet"),
        outcomes_file=str(artifacts.get("outcomes_file") or "outcomes.parquet"),
        experiments_subdir=str(artifacts.get("experiments_subdir") or "experiments"),
        runtime=runtime,
        raw={**block, "_enabled": bool(enabled)},
    )
    return settings


def settings_are_enabled(settings: TrendSettings) -> bool:
    return bool(settings.raw.get("_enabled", True))


def model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


def horizon_catalog(settings: TrendSettings) -> Dict[str, int]:
    return {h.label: h.bars for h in settings.horizons}
