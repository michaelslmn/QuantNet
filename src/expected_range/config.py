"""Configuration for the expected high-low price-range subsystem.

Everything is driven by the ``expected_range:`` block in
``config/default.yaml``.  The subsystem never creates a new page or changes an
existing signal: it only writes its own research ledger and exposes a section
on Price & regimes.

Units
-----
* A row stamped ``T`` is the 15-minute candle that closed at ``T``.
* Targets are log price offsets from the origin close:
  ``upper = ln(max(high[T+1:T+h+1]) / close[T])`` and
  ``lower = ln(min(low[T+1:T+h+1]) / close[T])``.
* All intervals are stored in log space and converted to price levels only for
  display.  ``range_width_pct`` is the interval width divided by the origin
  close.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..config import Config, load_config, resolve_path

MODEL_ORDER: Tuple[str, ...] = ("volatility", "quantile")


class ExpectedRangeConfigError(ValueError):
    """A malformed ``expected_range`` block, with the field named."""


@dataclass(frozen=True)
class Horizon:
    label: str
    bars: int

    def hours(self, bar_minutes: int) -> float:
        return float(self.bars) * float(bar_minutes) / 60.0


@dataclass
class ExpectedRangeSettings:
    enabled: bool
    symbol: str
    timeframe: str
    bar_minutes: int
    horizons: Tuple[Horizon, ...]
    primary_horizon: str

    data: Dict[str, Any]
    targets: Dict[str, Any]
    features: Dict[str, Any]
    models: Dict[str, Dict[str, Any]]
    enabled_models: Tuple[str, ...]
    calibration: Dict[str, Any]
    walk_forward: Dict[str, Any]
    evaluation: Dict[str, Any]
    api: Dict[str, Any]

    artifacts_dir: Path
    ledger_file: str
    outcomes_file: str
    experiments_subdir: str

    runtime: Dict[str, Any]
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

    @property
    def target_coverage(self) -> float:
        return float(self.calibration["coverage"])

    @property
    def alpha(self) -> float:
        return 1.0 - self.target_coverage

    def config_hash(self) -> str:
        payload = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": [[h.label, h.bars] for h in self.horizons],
            "primary_horizon": self.primary_horizon,
            "data": self.data,
            "targets": self.targets,
            "features": self.features,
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": {h.label: h.bars for h in self.horizons},
            "primary_horizon": self.primary_horizon,
            "data": dict(self.data),
            "targets": dict(self.targets),
            "features": dict(self.features),
            "models": {k: dict(v) for k, v in self.models.items()},
            "enabled_models": list(self.enabled_models),
            "calibration": dict(self.calibration),
            "walk_forward": dict(self.walk_forward),
            "evaluation": dict(self.evaluation),
            "api": dict(self.api),
            "artifacts": {
                "dir": str(self.artifacts_dir),
                "ledger_file": self.ledger_file,
                "outcomes_file": self.outcomes_file,
                "experiments_subdir": self.experiments_subdir,
            },
            "runtime": dict(self.runtime),
        }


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
        "quantiles": [0.1, 0.5, 0.9],
    },
    "features": {
        "ema_fast": 20,
        "ema_slow": 50,
        "atr_period": 14,
        "adx_period": 14,
        "vol_windows": [4, 12, 24, 48, 96],
        "range_windows": [20, 96],
        "volume_window": 24,
        "regime_adx_threshold": 20.0,
        "vol_percentile_window": 96,
    },
    "models": {
        "volatility": {
            "enabled": True,
            "har_weights": [0.20, 0.30, 0.50],
            "har_windows": [4, 24, 96],
            "atr_weight": 0.5,
            "ridge_alpha": 1.0,
        },
        "quantile": {
            "enabled": True,
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": 42,
            "verbosity": -1,
        },
    },
    "calibration": {
        "method": "joint_conformal",
        "coverage": 0.8,
        "min_samples": 20,
        "selection_window": 120,
        "selection_metric": "interval_score",
    },
    "walk_forward": {
        "initial_train_bars": 5000,
        "min_train_bars": 1500,
        "forecast_every_bars": 24,
        "refit_every_bars": 4000,
        "train_window": "expanding",
        "max_train_bars": None,
        "validation_fraction": 0.15,
        "max_origins": 300,
    },
    "evaluation": {
        "min_samples": 30,
        "period_bins": 4,
    },
    "api": {
        "default_horizon": "6h",
        "max_age_bars": 96,
    },
    "artifacts": {
        "dir": "outputs/expected_range",
        "ledger_file": "predictions.parquet",
        "outcomes_file": "outcomes.parquet",
        "experiments_subdir": "experiments",
    },
    "runtime": {
        "max_seconds": 3600,
        "on_model_failure": "continue",
    },
}


def _deep_fill(defaults: Mapping[str, Any], raw: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in defaults.items():
        out[key] = dict(value) if isinstance(value, Mapping) else value
    for key, value in raw.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            merged = dict(out[key])
            merged.update(value)
            out[key] = _deep_fill(out[key], merged)
        else:
            out[key] = value
    return out


def _mapping(value: Any, field_name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ExpectedRangeConfigError(f"expected_range.{field_name} must be a mapping")
    return dict(value)


def _as_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise ExpectedRangeConfigError(f"expected_range.{field_name} must be a boolean")


def _as_int(value: Any, field_name: str, *, minimum: int = 1) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise ExpectedRangeConfigError(f"expected_range.{field_name} must be an integer") from None
    if out < minimum:
        raise ExpectedRangeConfigError(
            f"expected_range.{field_name} must be >= {minimum}, got {out}"
        )
    return out


def _as_float(
    value: Any, field_name: str, *, minimum: float | None = None, maximum: float | None = None
) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ExpectedRangeConfigError(f"expected_range.{field_name} must be a number") from None
    if not 0 < abs(out) < float("inf"):
        raise ExpectedRangeConfigError(f"expected_range.{field_name} must be finite and non-zero")
    if minimum is not None and out < minimum:
        raise ExpectedRangeConfigError(
            f"expected_range.{field_name} must be >= {minimum}, got {out}"
        )
    if maximum is not None and out > maximum:
        raise ExpectedRangeConfigError(
            f"expected_range.{field_name} must be <= {maximum}, got {out}"
        )
    return out


def _bar_minutes(timeframe: str) -> int:
    match = re.fullmatch(r"(\d+)\s*([smhd])", str(timeframe).strip().lower())
    if not match:
        raise ExpectedRangeConfigError(f"unsupported timeframe {timeframe!r}")
    amount = int(match.group(1))
    unit = match.group(2)
    factor = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
    seconds = amount * factor
    if seconds < 60 or seconds % 60:
        raise ExpectedRangeConfigError(
            f"expected_range.timeframe must resolve to whole minutes, got {timeframe!r}"
        )
    return seconds // 60


def settings_from_config(cfg: Config | None = None) -> ExpectedRangeSettings:
    """Resolve and validate the ``expected_range`` block."""
    if cfg is None:
        cfg = load_config()
    raw = cfg.section("expected_range") if hasattr(cfg, "section") else {}
    block = _deep_fill(DEFAULTS, dict(raw or {}))

    enabled = _as_bool(block.get("enabled", True), "enabled")
    symbol = str(block.get("symbol") or "BTCUSDT").strip()
    timeframe = str(block.get("timeframe") or "15m").strip()
    bar_minutes = _bar_minutes(timeframe)

    horizons_raw = _mapping(block.get("horizons_bars"), "horizons_bars")
    if not horizons_raw:
        raise ExpectedRangeConfigError(
            "expected_range.horizons_bars must be a non-empty mapping of label -> bars"
        )
    horizons: List[Horizon] = []
    seen_labels: set[str] = set()
    seen_bars: set[int] = set()
    for label, bars in horizons_raw.items():
        label = str(label).strip()
        if not label or label in seen_labels:
            raise ExpectedRangeConfigError(
                f"expected_range.horizons_bars has an invalid or duplicate label {label!r}"
            )
        count = _as_int(bars, f"horizons_bars.{label}")
        if count in seen_bars:
            raise ExpectedRangeConfigError(
                f"expected_range.horizons_bars maps two labels to {count} bars"
            )
        seen_labels.add(label)
        seen_bars.add(count)
        horizons.append(Horizon(label=label, bars=count))
    horizons.sort(key=lambda item: item.bars)
    primary = str(block.get("primary_horizon") or "6h")
    if primary not in seen_labels:
        raise ExpectedRangeConfigError(
            f"expected_range.primary_horizon {primary!r} is not one of {sorted(seen_labels)}"
        )

    data = _mapping(block.get("data"), "data")
    targets = _mapping(block.get("targets"), "targets")
    features = _mapping(block.get("features"), "features")
    models_raw = _mapping(block.get("models"), "models")
    calibration = _mapping(block.get("calibration"), "calibration")
    walk_forward = _mapping(block.get("walk_forward"), "walk_forward")
    evaluation = _mapping(block.get("evaluation"), "evaluation")
    api = _mapping(block.get("api"), "api")
    artifacts = _mapping(block.get("artifacts"), "artifacts")
    runtime = _mapping(block.get("runtime"), "runtime")

    data["require_regular_spacing"] = _as_bool(
        data.get("require_regular_spacing", True), "data.require_regular_spacing"
    )
    data["max_gap_bars"] = _as_float(
        data.get("max_gap_bars", 4), "data.max_gap_bars", minimum=1.0
    )
    data["min_history_bars"] = _as_int(
        data.get("min_history_bars", 1000), "data.min_history_bars"
    )

    quantiles = targets.get("quantiles")
    if (
        not isinstance(quantiles, Sequence)
        or isinstance(quantiles, (str, bytes))
        or len(quantiles) != 3
    ):
        raise ExpectedRangeConfigError(
            "expected_range.targets.quantiles must be [lower, median, upper]"
        )
    clean_q = sorted(_as_float(q, "targets.quantiles") for q in quantiles)
    if not (0.0 < clean_q[0] < clean_q[1] < clean_q[2] < 1.0):
        raise ExpectedRangeConfigError(
            "expected_range.targets.quantiles must satisfy 0 < lower < median < upper < 1"
        )
    targets["quantiles"] = clean_q

    for name in (
        "ema_fast",
        "ema_slow",
        "atr_period",
        "adx_period",
        "volume_window",
        "vol_percentile_window",
    ):
        features[name] = _as_int(features.get(name), f"features.{name}")
    if features["ema_fast"] >= features["ema_slow"]:
        raise ExpectedRangeConfigError(
            "expected_range.features.ema_fast must be < ema_slow"
        )
    for name in ("vol_windows", "range_windows"):
        values = features.get(name)
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
            raise ExpectedRangeConfigError(f"expected_range.features.{name} must be a list")
        features[name] = sorted(
            {_as_int(value, f"features.{name}") for value in values}
        )
    features["regime_adx_threshold"] = _as_float(
        features.get("regime_adx_threshold", 20.0),
        "features.regime_adx_threshold",
        minimum=0.0,
    )

    models: Dict[str, Dict[str, Any]] = {}
    for name in MODEL_ORDER:
        section = _mapping(models_raw.get(name), f"models.{name}")
        section["enabled"] = _as_bool(section.get("enabled", True), f"models.{name}.enabled")
        models[name] = section
    enabled_models = tuple(name for name in MODEL_ORDER if models[name]["enabled"])
    if not enabled_models:
        raise ExpectedRangeConfigError(
            "expected_range.models must enable at least one candidate"
        )
    vol_cfg = models["volatility"]
    weights = vol_cfg.get("har_weights")
    if not isinstance(weights, Sequence) or isinstance(weights, (str, bytes)) or not weights:
        raise ExpectedRangeConfigError(
            "expected_range.models.volatility.har_weights must be a list"
        )
    vol_cfg["har_weights"] = [
        _as_float(w, "models.volatility.har_weights", minimum=0.0) for w in weights
    ]
    if float(np_sum(vol_cfg["har_weights"])) <= 0.0:
        raise ExpectedRangeConfigError(
            "expected_range.models.volatility.har_weights must sum to a positive value"
        )
    vol_cfg["atr_weight"] = _as_float(
        vol_cfg.get("atr_weight", 0.5), "models.volatility.atr_weight", minimum=0.0
    )
    vol_cfg["ridge_alpha"] = _as_float(
        vol_cfg.get("ridge_alpha", 1.0), "models.volatility.ridge_alpha", minimum=0.0
    )
    models["volatility"] = vol_cfg
    quantile_cfg = models["quantile"]
    for name in ("n_estimators", "num_leaves", "min_child_samples", "random_state"):
        quantile_cfg[name] = _as_int(quantile_cfg.get(name), f"models.quantile.{name}")
    quantile_cfg["learning_rate"] = _as_float(
        quantile_cfg.get("learning_rate", 0.03), "models.quantile.learning_rate", minimum=1e-6
    )
    for name in ("subsample", "colsample_bytree"):
        quantile_cfg[name] = _as_float(
            quantile_cfg.get(name, 0.8), f"models.quantile.{name}", minimum=1e-6, maximum=1.0
        )
    quantile_cfg["reg_lambda"] = _as_float(
        quantile_cfg.get("reg_lambda", 1.0), "models.quantile.reg_lambda", minimum=0.0
    )

    calibration["method"] = str(calibration.get("method") or "joint_conformal").strip().lower()
    if calibration["method"] != "joint_conformal":
        raise ExpectedRangeConfigError(
            "expected_range.calibration.method must be 'joint_conformal'"
        )
    calibration["coverage"] = _as_float(
        calibration.get("coverage", 0.8), "calibration.coverage", minimum=0.01, maximum=0.9999
    )
    calibration["min_samples"] = _as_int(
        calibration.get("min_samples", 20), "calibration.min_samples"
    )
    calibration["selection_window"] = _as_int(
        calibration.get("selection_window", 120), "calibration.selection_window"
    )
    calibration["selection_metric"] = str(
        calibration.get("selection_metric") or "interval_score"
    ).strip().lower()
    if calibration["selection_metric"] != "interval_score":
        raise ExpectedRangeConfigError(
            "expected_range.calibration.selection_metric must be 'interval_score'"
        )

    for name in (
        "initial_train_bars",
        "min_train_bars",
        "forecast_every_bars",
        "refit_every_bars",
        "max_origins",
    ):
        walk_forward[name] = _as_int(walk_forward.get(name), f"walk_forward.{name}")
    walk_forward["train_window"] = str(
        walk_forward.get("train_window") or "expanding"
    ).strip().lower()
    if walk_forward["train_window"] not in {"expanding", "rolling"}:
        raise ExpectedRangeConfigError(
            "expected_range.walk_forward.train_window must be expanding or rolling"
        )
    max_train = walk_forward.get("max_train_bars")
    walk_forward["max_train_bars"] = (
        None if max_train in (None, "", "null") else _as_int(max_train, "walk_forward.max_train_bars")
    )
    walk_forward["validation_fraction"] = _as_float(
        walk_forward.get("validation_fraction", 0.15),
        "walk_forward.validation_fraction",
        minimum=0.01,
        maximum=0.5,
    )

    evaluation["min_samples"] = _as_int(
        evaluation.get("min_samples", 30), "evaluation.min_samples"
    )
    evaluation["period_bins"] = _as_int(
        evaluation.get("period_bins", 4), "evaluation.period_bins"
    )
    api["max_age_bars"] = _as_int(api.get("max_age_bars", 96), "api.max_age_bars")
    if str(api.get("default_horizon") or primary) not in seen_labels:
        raise ExpectedRangeConfigError("expected_range.api.default_horizon is not a configured horizon")

    artifacts_raw = str(artifacts.get("dir") or "outputs/expected_range")
    artifacts_dir = Path(
        resolve_path(os.environ.get("QUANTNET_EXPECTED_RANGE_DIR", artifacts_raw))
    )
    runtime["max_seconds"] = _as_float(
        runtime.get("max_seconds", 3600), "runtime.max_seconds", minimum=1.0
    )
    runtime["on_model_failure"] = str(
        runtime.get("on_model_failure") or "continue"
    ).strip().lower()
    if runtime["on_model_failure"] not in {"continue", "fail"}:
        raise ExpectedRangeConfigError(
            "expected_range.runtime.on_model_failure must be continue or fail"
        )

    return ExpectedRangeSettings(
        enabled=enabled,
        symbol=symbol,
        timeframe=timeframe,
        bar_minutes=bar_minutes,
        horizons=tuple(horizons),
        primary_horizon=primary,
        data=data,
        targets=targets,
        features=features,
        models=models,
        enabled_models=enabled_models,
        calibration=calibration,
        walk_forward=walk_forward,
        evaluation=evaluation,
        api=api,
        artifacts_dir=artifacts_dir,
        ledger_file=str(artifacts.get("ledger_file") or "predictions.parquet"),
        outcomes_file=str(artifacts.get("outcomes_file") or "outcomes.parquet"),
        experiments_subdir=str(artifacts.get("experiments_subdir") or "experiments"),
        runtime=runtime,
        raw=dict(block),
    )


def np_sum(values: Sequence[float]) -> float:
    """Tiny local sum helper so config import does not require NumPy."""
    total = 0.0
    for value in values:
        total += float(value)
    return total
