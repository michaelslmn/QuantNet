"""Configuration for the expected-return forecasting subsystem.

Everything is driven by the ``expected_return:`` block in
``config/default.yaml``.  This module never writes that file.  It resolves the
block once into typed values, validates every field with an error that names it,
and records a stable hash so a prediction's provenance can be audited.

Units and conventions
---------------------
* Bars are 15-minute candles by default; a row stamped ``T`` is the candle that
  closed at ``T``.
* The forecast target is a **forward log return** ``ln(C[t+h] / C[t])``.  A
  simple return is displayed as ``exp(log_return) - 1`` and never mixed with a
  log return in the same column.
* Volatility is a per-horizon log-return standard deviation (a fraction, not a
  percentage) unless a column name ends in ``_pct`` or ``_annualized``.
* Probabilities are in ``[0, 1]``.  Direction is ``UP`` / ``DOWN`` /
  ``NEUTRAL``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..config import Config, load_config, resolve_path

MODEL_ORDER: Tuple[str, ...] = (
    "zero",
    "ridge",
    "lightgbm",
    "xgboost",
    "quantile",
    "catboost",
    "ensemble_equal",
    "ensemble_weighted",
)

MODEL_LABELS: Dict[str, str] = {
    "zero": "Zero-return baseline",
    "ridge": "Ridge",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "quantile": "LightGBM Q10/Q50/Q90",
    "catboost": "CatBoost (optional)",
    "ensemble_equal": "Equal-weight ensemble",
    "ensemble_weighted": "Validation-weighted ensemble",
}

FEATURE_GROUPS: Tuple[str, ...] = (
    "momentum",
    "trend",
    "volatility",
    "regime",
    "volume",
    "time",
    "structure",
)

DIRECTION_CLASSES: Tuple[str, ...] = ("DOWN", "NEUTRAL", "UP")


class ExpectedReturnConfigError(ValueError):
    """A malformed ``expected_return`` block, with the field named."""


@dataclass(frozen=True)
class Horizon:
    label: str
    bars: int

    @property
    def hours(self) -> float:
        return float(self.bars) * 0.25


@dataclass
class ExpectedReturnSettings:
    symbol: str
    timeframe: str
    bar_minutes: int
    horizons: Tuple[Horizon, ...]
    primary_horizon: str

    require_regular_spacing: bool
    max_gap_bars: int
    min_history_bars: int

    targets: Dict[str, Any]
    features: Dict[str, Any]
    regime: Dict[str, Any]
    volatility: Dict[str, Any]
    walk_forward: Dict[str, Any]
    evaluation: Dict[str, Any]
    models: Dict[str, Dict[str, Any]]
    enabled_models: Tuple[str, ...]

    artifacts_dir: Path
    ledger_file: str
    outcomes_file: str
    experiments_subdir: str
    bundle_subdir: str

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

    def horizon(self, label: str) -> Horizon:
        for h in self.horizons:
            if h.label == str(label):
                return h
        raise KeyError(
            f"unknown horizon {label!r}; configured: {[h.label for h in self.horizons]}"
        )

    def horizon_for_bars(self, bars: int) -> Horizon | None:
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
            "targets": self.targets,
            "features": self.features,
            "regime": self.regime,
            "volatility": self.raw.get("volatility", {}),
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

    def bundles_dir(self) -> Path:
        return self.artifacts_dir / self.bundle_subdir

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": {h.label: h.bars for h in self.horizons},
            "primary_horizon": self.primary_horizon,
            "targets": dict(self.targets),
            "features": dict(self.features),
            "regime": dict(self.regime),
            "volatility": dict(self.volatility),
            "walk_forward": dict(self.walk_forward),
            "evaluation": dict(self.evaluation),
            "models": {k: dict(v) for k, v in self.models.items()},
            "enabled_models": list(self.enabled_models),
            "artifacts_dir": str(self.artifacts_dir),
        }


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------
def _as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be an integer, got {value!r}"
        )
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be an integer, got {value!r}"
        ) from None
    if isinstance(value, float) and not float(value).is_integer():
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be a whole number, got {value!r}"
        )
    if minimum is not None and out < minimum:
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be >= {minimum}, got {out}"
        )
    return out


def _as_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be numeric, got {value!r}"
        ) from None
    if not (out == out) or out in (float("inf"), float("-inf")):
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be finite, got {value!r}"
        )
    if minimum is not None and out < minimum:
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be >= {minimum}, got {out}"
        )
    if maximum is not None and out > maximum:
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be <= {maximum}, got {out}"
        )
    return out


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {
        "true",
        "false",
        "yes",
        "no",
    }:
        return value.strip().lower() in {"true", "yes"}
    raise ExpectedReturnConfigError(
        f"expected_return.{name} must be true/false, got {value!r}"
    )


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ExpectedReturnConfigError(
            f"expected_return.{name} must be a mapping, got {type(value).__name__}"
        )
    return dict(value)


def _bar_minutes(timeframe: str) -> int:
    import pandas as pd

    from ..data_loader import freq_to_timedelta

    try:
        delta = freq_to_timedelta(str(timeframe))
    except Exception as exc:  # pragma: no cover - bad alias
        raise ExpectedReturnConfigError(
            f"expected_return.timeframe {timeframe!r} is not a pandas frequency: {exc}"
        ) from exc
    minutes = int(delta / pd.Timedelta(minutes=1))
    if minutes <= 0:
        raise ExpectedReturnConfigError(
            f"expected_return.timeframe {timeframe!r} resolves to {minutes} minutes"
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
    "data": {
        "require_regular_spacing": True,
        "max_gap_bars": 4,
        "min_history_bars": 1000,
    },
    "targets": {
        "direction_neutral_bps": 5.0,
    },
    "features": {
        "groups": list(FEATURE_GROUPS[:6]),
        "ema_fast": 20,
        "ema_slow": 50,
        "atr_period": 14,
        "adx_period": 14,
        "rsi_period": 14,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
        "vol_windows": [4, 12, 24, 48, 96],
        "volume_window": 24,
    },
    "regime": {
        "enabled": True,
        "n_components": 4,
        "n_iter": 100,
        "n_init": 2,
        "burnin_bars": 2000,
        "refit_every_bars": None,
    },
    "volatility": {
        "method": "har",
        "garch_window_bars": 4000,
        "har_window_bars": 5000,
        "har_windows_bars": [1, 4, 24, 96],
        "interval_coverage": 0.8,
    },
    "walk_forward": {
        "initial_train_bars": 5000,
        "min_train_bars": 1000,
        "forecast_every_bars": 20,
        "refit_every_bars": 1500,
        "train_window": "expanding",
        "max_train_bars": None,
        "validation_fraction": 0.15,
        "warmup_bars": 200,
        "max_origins": None,
    },
    "evaluation": {
        "min_samples": 30,
        "bootstrap_reps": 200,
        "bootstrap_block_bars": 24,
        "seed": 42,
        "neutral_band_bps": 5.0,
        "fee_bps": 5.0,
        "slippage_bps": 1.0,
        "strong_probability": 0.5,
        "period_bins": 3,
    },
    "models": {
        "zero": {"enabled": True},
        "ridge": {"enabled": True, "alpha": 1.0},
        "lightgbm": {
            "enabled": True,
            "n_estimators": 400,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "objective": "huber",
            "huber_alpha": 1.0,
            "early_stopping_rounds": 40,
            "random_state": 42,
        },
        "xgboost": {
            "enabled": True,
            "n_estimators": 400,
            "learning_rate": 0.03,
            "max_depth": 6,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "early_stopping_rounds": 40,
            "random_state": 42,
        },
        "quantile": {
            "enabled": True,
            "quantiles": [0.1, 0.5, 0.9],
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "early_stopping_rounds": 40,
            "random_state": 42,
        },
        "catboost": {
            "enabled": False,
            "iterations": 400,
            "depth": 6,
            "learning_rate": 0.03,
            "l2_leaf_reg": 3.0,
            "random_seed": 42,
        },
        "ensemble": {"enabled": True, "mode": "both"},
    },
    "api": {"default_horizon": "6h", "max_age_bars": 8},
    "artifacts": {
        "dir": "outputs/expected_return",
        "ledger_file": "predictions.parquet",
        "outcomes_file": "outcomes.parquet",
        "experiments_subdir": "experiments",
        "bundle_subdir": "bundles",
    },
    "runtime": {"max_seconds": 3600, "on_model_failure": "continue"},
}


def settings_from_config(cfg: Config | None = None) -> ExpectedReturnSettings:
    """Resolve and validate the ``expected_return`` block."""
    if cfg is None:
        cfg = load_config()
    raw = cfg.section("expected_return") if hasattr(cfg, "section") else {}
    block = _deep_fill(DEFAULTS, dict(raw or {}))

    enabled = _as_bool(block.get("enabled", True), "enabled")
    symbol = str(block.get("symbol") or "BTCUSDT").strip()
    timeframe = str(block.get("timeframe") or "15m").strip()
    bar_minutes = _bar_minutes(timeframe)

    horizons_raw = block.get("horizons_bars")
    if not isinstance(horizons_raw, Mapping) or not horizons_raw:
        raise ExpectedReturnConfigError(
            "expected_return.horizons_bars must be a non-empty mapping of label -> bars"
        )
    horizons: List[Horizon] = []
    seen_labels: set[str] = set()
    seen_bars: set[int] = set()
    for label, bars in horizons_raw.items():
        label = str(label).strip()
        if not label:
            raise ExpectedReturnConfigError(
                "expected_return.horizons_bars has an empty label"
            )
        if label in seen_labels:
            raise ExpectedReturnConfigError(
                f"expected_return.horizons_bars has duplicate label {label!r}"
            )
        hbars = _as_int(bars, f"horizons_bars.{label}", minimum=1)
        if hbars in seen_bars:
            raise ExpectedReturnConfigError(
                f"expected_return.horizons_bars maps two labels to {hbars} bars"
            )
        seen_labels.add(label)
        seen_bars.add(hbars)
        horizons.append(Horizon(label=label, bars=hbars))
    horizons.sort(key=lambda h: h.bars)

    primary = str(block.get("primary_horizon") or "6h")
    if primary not in seen_labels:
        raise ExpectedReturnConfigError(
            f"expected_return.primary_horizon {primary!r} is not one of {sorted(seen_labels)}"
        )

    data_cfg = _mapping(block.get("data"), "data")
    targets_cfg = _mapping(block.get("targets"), "targets")
    features = _mapping(block.get("features"), "features")
    regime = _mapping(block.get("regime"), "regime")
    vol_cfg = _mapping(block.get("volatility"), "volatility")
    wf_cfg = _mapping(block.get("walk_forward"), "walk_forward")
    eval_cfg = _mapping(block.get("evaluation"), "evaluation")
    models_raw = _mapping(block.get("models"), "models")
    artifacts = _mapping(block.get("artifacts"), "artifacts")
    api = _mapping(block.get("api"), "api")
    runtime = _mapping(block.get("runtime"), "runtime")

    targets_cfg["direction_neutral_bps"] = _as_float(
        targets_cfg.get("direction_neutral_bps"),
        "targets.direction_neutral_bps",
        minimum=0.0,
    )

    groups = features.get("groups")
    if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)):
        raise ExpectedReturnConfigError(
            "expected_return.features.groups must be a list of feature group names"
        )
    clean_groups: List[str] = []
    for group in groups:
        name = str(group).strip()
        if name not in FEATURE_GROUPS:
            raise ExpectedReturnConfigError(
                f"expected_return.features.groups contains {name!r}; "
                f"allowed: {list(FEATURE_GROUPS)}"
            )
        if name not in clean_groups:
            clean_groups.append(name)
    if not clean_groups:
        raise ExpectedReturnConfigError(
            "expected_return.features.groups must select at least one group"
        )
    features["groups"] = clean_groups
    for name in (
        "ema_fast",
        "ema_slow",
        "atr_period",
        "adx_period",
        "rsi_period",
        "macd_fast",
        "macd_slow",
        "macd_signal",
        "volume_window",
    ):
        features[name] = _as_int(features.get(name), f"features.{name}", minimum=2)
    if features["ema_fast"] >= features["ema_slow"]:
        raise ExpectedReturnConfigError(
            "expected_return.features.ema_fast must be < ema_slow, got "
            f"{features['ema_fast']} and {features['ema_slow']}"
        )
    if features["macd_fast"] >= features["macd_slow"]:
        raise ExpectedReturnConfigError(
            "expected_return.features.macd_fast must be < macd_slow"
        )
    windows = features.get("vol_windows")
    if not isinstance(windows, Sequence) or isinstance(windows, (str, bytes)):
        raise ExpectedReturnConfigError(
            "expected_return.features.vol_windows must be a list of bar counts"
        )
    features["vol_windows"] = sorted(
        {_as_int(w, "features.vol_windows", minimum=1) for w in windows}
    )
    if not features["vol_windows"]:
        raise ExpectedReturnConfigError(
            "expected_return.features.vol_windows must not be empty"
        )

    regime["enabled"] = _as_bool(regime.get("enabled", True), "regime.enabled")
    regime["n_components"] = _as_int(
        regime.get("n_components", 4), "regime.n_components", minimum=1
    )
    regime["n_iter"] = _as_int(regime.get("n_iter", 100), "regime.n_iter", minimum=1)
    regime["n_init"] = _as_int(regime.get("n_init", 2), "regime.n_init", minimum=1)
    regime["burnin_bars"] = _as_int(
        regime.get("burnin_bars", 2000), "regime.burnin_bars", minimum=100
    )
    refit_regime = regime.get("refit_every_bars")
    if refit_regime is not None:
        regime["refit_every_bars"] = _as_int(
            refit_regime, "regime.refit_every_bars", minimum=1
        )

    vol_method = str(vol_cfg.get("method") or "har").lower()
    if vol_method not in {"har", "garch", "gjr_garch", "auto"}:
        raise ExpectedReturnConfigError(
            "expected_return.volatility.method must be har/garch/gjr_garch/auto"
        )
    vol_cfg["method"] = vol_method
    vol_cfg["garch_window_bars"] = _as_int(
        vol_cfg.get("garch_window_bars", 4000),
        "volatility.garch_window_bars",
        minimum=250,
    )
    vol_cfg["har_window_bars"] = _as_int(
        vol_cfg.get("har_window_bars", 5000),
        "volatility.har_window_bars",
        minimum=250,
    )
    har_windows = vol_cfg.get("har_windows_bars")
    if not isinstance(har_windows, Sequence) or isinstance(har_windows, (str, bytes)):
        raise ExpectedReturnConfigError(
            "expected_return.volatility.har_windows_bars must be a list of bar counts"
        )
    vol_cfg["har_windows_bars"] = sorted(
        {_as_int(w, "volatility.har_windows_bars", minimum=1) for w in har_windows}
    )
    if not vol_cfg["har_windows_bars"]:
        raise ExpectedReturnConfigError(
            "expected_return.volatility.har_windows_bars must not be empty"
        )
    vol_cfg["interval_coverage"] = _as_float(
        vol_cfg.get("interval_coverage", 0.8),
        "volatility.interval_coverage",
        minimum=0.5,
        maximum=0.999,
    )

    for name in ("initial_train_bars", "min_train_bars", "forecast_every_bars"):
        wf_cfg[name] = _as_int(wf_cfg.get(name), f"walk_forward.{name}", minimum=1)
    if int(wf_cfg["min_train_bars"]) > int(wf_cfg["initial_train_bars"]):
        raise ExpectedReturnConfigError(
            "expected_return.walk_forward.min_train_bars must be <= initial_train_bars"
        )
    refit = wf_cfg.get("refit_every_bars")
    wf_cfg["refit_every_bars"] = (
        None if refit in (None, 0, "null") else _as_int(refit, "walk_forward.refit_every_bars", minimum=1)
    )
    if str(wf_cfg.get("train_window", "expanding")) not in {"expanding", "rolling"}:
        raise ExpectedReturnConfigError(
            "expected_return.walk_forward.train_window must be 'expanding' or 'rolling'"
        )
    max_train = wf_cfg.get("max_train_bars")
    wf_cfg["max_train_bars"] = (
        None if max_train in (None, 0, "null") else _as_int(max_train, "walk_forward.max_train_bars", minimum=1)
    )
    if wf_cfg["train_window"] == "rolling" and wf_cfg["max_train_bars"] is None:
        raise ExpectedReturnConfigError(
            "expected_return.walk_forward.max_train_bars is required for a rolling window"
        )
    wf_cfg["validation_fraction"] = _as_float(
        wf_cfg.get("validation_fraction"),
        "walk_forward.validation_fraction",
        minimum=0.05,
        maximum=0.5,
    )
    wf_cfg["warmup_bars"] = _as_int(
        wf_cfg.get("warmup_bars", 200), "walk_forward.warmup_bars", minimum=1
    )
    max_origins = wf_cfg.get("max_origins")
    wf_cfg["max_origins"] = (
        None if max_origins in (None, 0, "null") else _as_int(max_origins, "walk_forward.max_origins", minimum=1)
    )

    for name in (
        "min_samples",
        "bootstrap_reps",
        "bootstrap_block_bars",
        "seed",
        "period_bins",
    ):
        eval_cfg[name] = _as_int(eval_cfg.get(name), f"evaluation.{name}", minimum=1)
    for name in (
        "neutral_band_bps",
        "fee_bps",
        "slippage_bps",
        "strong_probability",
    ):
        eval_cfg[name] = _as_float(eval_cfg.get(name), f"evaluation.{name}", minimum=0.0)

    models: Dict[str, Dict[str, Any]] = {}
    enabled_models: List[str] = []
    for model_id in MODEL_ORDER:
        if model_id in {"ensemble_equal", "ensemble_weighted"}:
            merged = _deep_fill(
                DEFAULTS["models"]["ensemble"], models_raw.get("ensemble", {})
            )
            mode = str(merged.get("mode") or "both").lower()
            if mode not in {"both", "equal", "weighted", "off"}:
                raise ExpectedReturnConfigError(
                    "expected_return.models.ensemble.mode must be both/equal/weighted/off"
                )
            merged["enabled"] = (
                _as_bool(merged.get("enabled", True), "models.ensemble.enabled")
                and mode != "off"
                and (mode == "both" or mode == model_id.split("_", 1)[1])
            )
        else:
            merged = _deep_fill(DEFAULTS["models"].get(model_id, {}), models_raw.get(model_id, {}))
            merged["enabled"] = _as_bool(
                merged.get("enabled", False), f"models.{model_id}.enabled"
            )
        models[model_id] = merged
        if merged["enabled"]:
            enabled_models.append(model_id)

    if "zero" not in enabled_models:
        enabled_models.insert(0, "zero")
        models["zero"]["enabled"] = True
    if len(enabled_models) < 2:
        raise ExpectedReturnConfigError(
            "expected_return.models enables no model besides the zero baseline"
        )

    for model_id in enabled_models:
        merged = models[model_id]
        if model_id == "ridge":
            merged["alpha"] = _as_float(merged.get("alpha"), "models.ridge.alpha", minimum=0.0)
        elif model_id in {"lightgbm", "xgboost", "quantile"}:
            for name in ("n_estimators", "learning_rate"):
                if name == "learning_rate":
                    _as_float(merged.get(name), f"models.{model_id}.{name}", minimum=1e-9)
                else:
                    _as_int(merged.get(name), f"models.{model_id}.{name}", minimum=1)
            if model_id == "xgboost":
                _as_int(merged.get("max_depth"), "models.xgboost.max_depth", minimum=1)
                _as_int(
                    merged.get("min_child_weight"),
                    "models.xgboost.min_child_weight",
                    minimum=1,
                )
            else:
                _as_int(merged.get("num_leaves"), f"models.{model_id}.num_leaves", minimum=2)
                _as_int(
                    merged.get("min_child_samples"),
                    f"models.{model_id}.min_child_samples",
                    minimum=1,
                )
            for name in ("subsample", "colsample_bytree", "reg_lambda"):
                _as_float(merged.get(name), f"models.{model_id}.{name}", minimum=0.0)
        elif model_id == "catboost":
            for name in ("iterations", "depth"):
                _as_int(merged.get(name), f"models.catboost.{name}", minimum=1)
            for name in ("learning_rate", "l2_leaf_reg"):
                _as_float(merged.get(name), f"models.catboost.{name}", minimum=0.0)
        elif model_id == "quantile":
            pass
    quantiles = models["quantile"].get("quantiles")
    if not isinstance(quantiles, Sequence) or isinstance(quantiles, (str, bytes)):
        raise ExpectedReturnConfigError(
            "expected_return.models.quantile.quantiles must be a list of fractions"
        )
    clean_q = sorted(
        {
            _as_float(q, "models.quantile.quantiles", minimum=0.0, maximum=1.0)
            for q in quantiles
        }
    )
    if len(clean_q) < 2 or clean_q[0] <= 0.0 or clean_q[-1] >= 1.0:
        raise ExpectedReturnConfigError(
            "expected_return.models.quantile.quantiles must contain at least two values "
            "strictly between 0 and 1"
        )
    models["quantile"]["quantiles"] = clean_q

    _as_float(runtime.get("max_seconds"), "runtime.max_seconds", minimum=1.0)
    policy = str(runtime.get("on_model_failure") or "continue").lower()
    if policy not in {"continue", "fail"}:
        raise ExpectedReturnConfigError(
            "expected_return.runtime.on_model_failure must be 'continue' or 'fail'"
        )
    runtime["on_model_failure"] = policy

    artifacts_dir_raw = os.environ.get(
        "QUANTNET_EXPECTED_RETURN_DIR",
        str(artifacts.get("dir") or "outputs/expected_return"),
    )
    artifacts_dir = Path(resolve_path(artifacts_dir_raw))

    api_horizon = str(api.get("default_horizon") or primary)
    if api_horizon not in seen_labels:
        raise ExpectedReturnConfigError(
            f"expected_return.api.default_horizon {api_horizon!r} is not configured"
        )
    api["default_horizon"] = api_horizon
    api["max_age_bars"] = _as_int(api.get("max_age_bars"), "api.max_age_bars", minimum=1)

    return ExpectedReturnSettings(
        symbol=symbol,
        timeframe=timeframe,
        bar_minutes=bar_minutes,
        horizons=tuple(horizons),
        primary_horizon=primary,
        require_regular_spacing=_as_bool(
            data_cfg.get("require_regular_spacing", True),
            "data.require_regular_spacing",
        ),
        max_gap_bars=_as_int(
            data_cfg.get("max_gap_bars", 4), "data.max_gap_bars", minimum=1
        ),
        min_history_bars=_as_int(
            data_cfg.get("min_history_bars", 1000),
            "data.min_history_bars",
            minimum=2,
        ),
        targets=targets_cfg,
        features=features,
        regime=regime,
        volatility=vol_cfg,
        walk_forward=wf_cfg,
        evaluation=eval_cfg,
        models=models,
        enabled_models=tuple(enabled_models),
        artifacts_dir=artifacts_dir,
        ledger_file=str(artifacts.get("ledger_file") or "predictions.parquet"),
        outcomes_file=str(artifacts.get("outcomes_file") or "outcomes.parquet"),
        experiments_subdir=str(artifacts.get("experiments_subdir") or "experiments"),
        bundle_subdir=str(artifacts.get("bundle_subdir") or "bundles"),
        runtime=runtime,
        raw={**block, "_enabled": bool(enabled)},
    )


def settings_are_enabled(settings: ExpectedReturnSettings) -> bool:
    return bool(settings.raw.get("_enabled", True))


def model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


def horizon_catalog(settings: ExpectedReturnSettings) -> Dict[str, int]:
    return {h.label: h.bars for h in settings.horizons}
