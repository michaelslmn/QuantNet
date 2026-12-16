"""Configuration for Market Structure & Price Action Intelligence.

Causal research module for BTCUSDT 15-minute candles. Every forecast is made
from information available at the forecast timestamp and evaluated only after
its outcome window matures.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ..config import Config, load_config, resolve_path


class MarketStructureConfigError(ValueError):
    """Invalid market_structure config."""


@dataclass(frozen=True)
class Horizon:
    label: str
    bars: int


DEFAULT_HORIZONS: Tuple[Horizon, ...] = (
    Horizon("1h", 4),
    Horizon("2h", 8),
    Horizon("3h", 12),
    Horizon("6h", 24),
)

TASKS: Tuple[str, ...] = (
    "market_structure",
    "swing_high",
    "swing_low",
    "range_expansion",
    "range_contraction",
    "breakout_failure",
    "support_breakdown",
    "resistance_breakout",
    "price_acceleration",
    "price_exhaustion",
    "time_to_target",
    "time_to_reversal",
)

MODEL_ORDER: Tuple[str, ...] = (
    "baseline",
    "logistic",
    "ridge",
    "lightgbm",
    "xgboost",
)


@dataclass
class MarketStructureSettings:
    enabled: bool
    symbol: str
    timeframe: str
    bar_minutes: int
    horizons: Tuple[Horizon, ...]
    primary_horizon: str

    structure: Dict[str, Any]
    targets: Dict[str, Any]
    features: Dict[str, Any]
    models: Dict[str, Dict[str, Any]]
    enabled_models: Tuple[str, ...]
    walk_forward: Dict[str, Any]
    evaluation: Dict[str, Any]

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

    def horizon(self, label: str) -> Horizon:
        for h in self.horizons:
            if h.label == str(label):
                return h
        raise KeyError(f"unknown horizon {label!r}")

    def config_hash(self) -> str:
        payload = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": [[h.label, h.bars] for h in self.horizons],
            "primary_horizon": self.primary_horizon,
            "structure": self.structure,
            "targets": self.targets,
            "features": self.features,
            "models": self.models,
            "enabled_models": list(self.enabled_models),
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
            "structure": dict(self.structure),
            "targets": dict(self.targets),
            "features": dict(self.features),
            "models": {k: dict(v) for k, v in self.models.items()},
            "enabled_models": list(self.enabled_models),
            "walk_forward": dict(self.walk_forward),
            "evaluation": dict(self.evaluation),
            "artifacts_dir": str(self.artifacts_dir),
            "runtime": dict(self.runtime),
        }


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise MarketStructureConfigError(f"market_structure.{name} must be a mapping")
    return dict(value)


def _as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    try:
        out = int(value)
    except Exception as exc:
        raise MarketStructureConfigError(f"market_structure.{name} must be int, got {value!r}") from exc
    if isinstance(value, bool):
        raise MarketStructureConfigError(f"market_structure.{name} must be int, got bool")
    if minimum is not None and out < minimum:
        raise MarketStructureConfigError(f"market_structure.{name} must be >= {minimum}, got {out}")
    return out


def _as_float(value: Any, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    try:
        out = float(value)
    except Exception as exc:
        raise MarketStructureConfigError(f"market_structure.{name} must be numeric, got {value!r}") from exc
    if minimum is not None and out < minimum:
        raise MarketStructureConfigError(f"market_structure.{name} must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise MarketStructureConfigError(f"market_structure.{name} must be <= {maximum}, got {out}")
    return out


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0", "yes", "no"}:
        return value.strip().lower() in {"true", "1", "yes"}
    raise MarketStructureConfigError(f"market_structure.{name} must be bool, got {value!r}")


def settings_from_config(cfg: Optional[Config] = None) -> MarketStructureSettings:
    if cfg is None:
        cfg = load_config()
    raw = _mapping(cfg.get("market_structure", {}), "market_structure")
    enabled = _as_bool(raw.get("enabled", True), "enabled")
    symbol = str(raw.get("symbol", cfg.get("data.symbol", "BTCUSDT")))
    timeframe = str(raw.get("timeframe", cfg.get("data.timeframe", "15m")))
    bar_minutes = _as_int(raw.get("bar_minutes", cfg.get("data.bar_minutes", 15)), "bar_minutes", minimum=1)

    horizons_raw = raw.get("horizons", {"1h": 4, "2h": 8, "3h": 12, "6h": 24})
    if isinstance(horizons_raw, Mapping):
        items = list(horizons_raw.items())
    else:
        items = [(str(h.get("label")), h.get("bars")) for h in horizons_raw]
    horizons = tuple(Horizon(str(label), _as_int(bars, f"horizons.{label}", minimum=1)) for label, bars in items)
    if not horizons:
        horizons = DEFAULT_HORIZONS
    primary = str(raw.get("primary_horizon", "2h"))
    if primary not in {h.label for h in horizons}:
        primary = horizons[min(1, len(horizons)-1)].label

    structure = {
        "swing_left_bars": 2,
        "swing_right_bars": 2,
        "min_swing_atr": 0.25,
        "bos_atr_buffer": 0.10,
        "mss_lookback_swings": 6,
        "support_resistance_lookback": 96,
        "level_tolerance_atr": 0.35,
        "min_level_touches": 2,
        **_mapping(raw.get("structure"), "structure"),
    }
    structure["swing_left_bars"] = _as_int(structure["swing_left_bars"], "structure.swing_left_bars", minimum=1)
    structure["swing_right_bars"] = _as_int(structure["swing_right_bars"], "structure.swing_right_bars", minimum=1)
    structure["min_swing_atr"] = _as_float(structure["min_swing_atr"], "structure.min_swing_atr", minimum=0.0)
    structure["bos_atr_buffer"] = _as_float(structure["bos_atr_buffer"], "structure.bos_atr_buffer", minimum=0.0)

    targets = {
        "swing_horizons_bars": [4, 8, 12, 24],
        "breakout_horizons_bars": [4, 8, 12, 24],
        "target_atr_multiple": 1.0,
        "reversal_min_move_atr": 1.0,
        "neutral_band_bps": 5.0,
        **_mapping(raw.get("targets"), "targets"),
    }

    features = {
        "groups": ["price", "momentum", "volatility", "volume", "structure", "regime"],
        "rsi_period": 14,
        "atr_period": 14,
        "adx_period": 14,
        "ema_fast": 20,
        "ema_slow": 50,
        "vol_windows": [4, 12, 24, 48, 96],
        **_mapping(raw.get("features"), "features"),
    }

    models = {
        "baseline": {"enabled": True},
        "logistic": {"enabled": True, "C": 1.0, "max_iter": 400},
        "ridge": {"enabled": True, "alpha": 1.0},
        "lightgbm": {"enabled": True, "n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
        "xgboost": {"enabled": True, "n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
        **{k: _mapping(v, f"models.{k}") for k, v in _mapping(raw.get("models"), "models").items()},
    }
    enabled_models = []
    for name in MODEL_ORDER:
        if _as_bool(models.get(name, {}).get("enabled", True), f"models.{name}.enabled"):
            enabled_models.append(name)

    walk_forward = {
        "initial_train_bars": 4000,
        "min_train_bars": 1500,
        "train_window": "expanding",
        "max_train_bars": None,
        "validation_fraction": 0.15,
        "forecast_every_bars": 24,
        "refit_every_bars": 96,
        "max_origins": 400,
        "embargo_bars": None,
        "purge_matured_only": True,
        **_mapping(raw.get("walk_forward"), "walk_forward"),
    }
    walk_forward["initial_train_bars"] = _as_int(walk_forward["initial_train_bars"], "walk_forward.initial_train_bars", minimum=200)
    walk_forward["min_train_bars"] = _as_int(walk_forward["min_train_bars"], "walk_forward.min_train_bars", minimum=100)
    walk_forward["forecast_every_bars"] = _as_int(walk_forward["forecast_every_bars"], "walk_forward.forecast_every_bars", minimum=1)
    walk_forward["refit_every_bars"] = _as_int(walk_forward["refit_every_bars"], "walk_forward.refit_every_bars", minimum=1)
    walk_forward["max_origins"] = _as_int(walk_forward["max_origins"], "walk_forward.max_origins", minimum=10)

    evaluation = {
        "min_samples": 30,
        "bootstrap_reps": 200,
        "bootstrap_block_bars": 24,
        "quantiles": [0.1, 0.5, 0.9],
        **_mapping(raw.get("evaluation"), "evaluation"),
    }

    artifacts_dir = os.environ.get("QUANTNET_MARKET_STRUCTURE_DIR") or raw.get("artifacts_dir") or "outputs/market_structure"
    runtime = {"on_model_failure": "continue", "auto_refresh_window_bars": 15000, **_mapping(raw.get("runtime"), "runtime")}

    return MarketStructureSettings(
        enabled=enabled,
        symbol=symbol,
        timeframe=timeframe,
        bar_minutes=bar_minutes,
        horizons=horizons,
        primary_horizon=primary,
        structure=structure,
        targets=targets,
        features=features,
        models=models,
        enabled_models=tuple(enabled_models),
        walk_forward=walk_forward,
        evaluation=evaluation,
        artifacts_dir=Path(resolve_path(str(artifacts_dir))),
        ledger_file=str(raw.get("ledger_file", "ledger.parquet")),
        outcomes_file=str(raw.get("outcomes_file", "evaluations.parquet")),
        experiments_subdir=str(raw.get("experiments_subdir", "experiments")),
        runtime=runtime,
        raw=raw,
    )


def settings_are_enabled(settings: MarketStructureSettings) -> bool:
    return bool(settings.enabled)
