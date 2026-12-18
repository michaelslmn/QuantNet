"""Configuration for Market Liquidity & Order Flow Intelligence."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ..config import Config, load_config, resolve_path


class LiquidityConfigError(ValueError):
    """Invalid liquidity_intelligence config."""


@dataclass(frozen=True)
class Horizon:
    label: str
    bars: int


DEFAULT_HORIZONS: Tuple[Horizon, ...] = (
    Horizon("15m", 1),
    Horizon("1h", 4),
    Horizon("6h", 24),
)

TASKS: Tuple[str, ...] = (
    "liquidity_score",
    "liquidity_regime",
    "bid_ask_spread_bps",
    "spread_expansion",
    "order_book_imbalance",
    "buy_side_pressure",
    "sell_side_pressure",
    "order_book_depth",
    "market_impact_bps",
    "slippage_bps",
    "liquidity_depletion",
    "large_order_activity",
    "liquidation_cascade",
)

REGRESSION_TASKS = {
    "liquidity_score",
    "bid_ask_spread_bps",
    "order_book_imbalance",
    "buy_side_pressure",
    "sell_side_pressure",
    "order_book_depth",
    "market_impact_bps",
    "slippage_bps",
    "large_order_activity",
}
CLASSIFICATION_TASKS = {
    "liquidity_regime",
    "spread_expansion",
    "liquidity_depletion",
    "liquidation_cascade",
}

MODEL_ORDER: Tuple[str, ...] = (
    "baseline",
    "rolling",
    "ridge",
    "random_forest",
    "lightgbm",
    "tcn",
    "lstm",
    "gru",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise LiquidityConfigError(msg)


def _mapping(value: Any, name: str) -> Dict[str, Any]:
    _require(isinstance(value, Mapping), f"liquidity_intelligence.{name} must be a mapping")
    return dict(value)


def _as_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    _require(_is_int(value), f"liquidity_intelligence.{name} must be an integer")
    iv = int(value)
    if min_value is not None:
        _require(iv >= min_value, f"liquidity_intelligence.{name} must be >= {min_value}")
    return iv


def _as_float(value: Any, name: str, *, min_value: float | None = None) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"liquidity_intelligence.{name} must be numeric")
    fv = float(value)
    if min_value is not None:
        _require(fv >= min_value, f"liquidity_intelligence.{name} must be >= {min_value}")
    return fv


def _as_bool(value: Any, name: str) -> bool:
    _require(isinstance(value, bool), f"liquidity_intelligence.{name} must be boolean")
    return bool(value)


def _as_str(value: Any, name: str) -> str:
    _require(isinstance(value, str) and value.strip(), f"liquidity_intelligence.{name} must be a non-empty string")
    return value.strip()


def _parse_horizons(raw: Any) -> Tuple[Horizon, ...]:
    _require(isinstance(raw, Mapping) and raw, "liquidity_intelligence.horizons must be a non-empty mapping")
    out = []
    for label, bars in raw.items():
        _require(isinstance(label, str) and label.strip(), "liquidity_intelligence horizon labels must be strings")
        _require(_is_int(bars) and int(bars) > 0, f"liquidity_intelligence.horizons.{label} must be a positive integer")
        out.append(Horizon(label.strip(), int(bars)))
    seen = set()
    for h in out:
        _require(h.label not in seen, f"duplicate horizon label {h.label!r}")
        seen.add(h.label)
    return tuple(out)


@dataclass
class LiquidityIntelligenceSettings:
    enabled: bool
    symbol: str
    exchange: str
    bar_minutes: int
    primary_horizon: str
    horizons: Tuple[Horizon, ...]
    collector: Dict[str, Any]
    features: Dict[str, Any]
    targets: Dict[str, Any]
    score: Dict[str, Any]
    models: Dict[str, Dict[str, Any]]
    enabled_models: Tuple[str, ...]
    walk_forward: Dict[str, Any]
    evaluation: Dict[str, Any]
    storage: Dict[str, Any]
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
    def primary_bars(self) -> int:
        return self.horizon_bars[self.primary_horizon]

    @property
    def horizon_labels(self) -> Tuple[str, ...]:
        return tuple(h.label for h in self.horizons)

    def config_hash(self) -> str:
        payload = {
            "symbol": self.symbol,
            "exchange": self.exchange,
            "bar_minutes": self.bar_minutes,
            "primary_horizon": self.primary_horizon,
            "horizons": self.horizon_bars,
            "collector": self.collector,
            "features": self.features,
            "targets": self.targets,
            "score": self.score,
            "models": {k: self.models.get(k, {}) for k in self.enabled_models},
            "walk_forward": self.walk_forward,
            "evaluation": self.evaluation,
            "storage": {k: v for k, v in self.storage.items() if k != "root"},
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def storage_root(self) -> Path:
        root = Path(self.storage.get("root", "data/liquidity"))
        if not root.is_absolute():
            # resolve relative to CWD (repo root in normal runs)
            root = (Path.cwd() / root).resolve()
        return root

    def storage_dir(self, key: str, default: str) -> Path:
        p = Path(self.storage.get(key, default))
        if p.is_absolute():
            return p
        return self.storage_root() / p

    def snapshots_dir(self) -> Path:
        return self.storage_dir("snapshots_dir", "snapshots")

    def depth_updates_dir(self) -> Path:
        return self.storage_dir("depth_updates_dir", "depth_updates")

    def trades_dir(self) -> Path:
        return self.storage_dir("trades_dir", "trades")

    def liquidations_dir(self) -> Path:
        return self.storage_dir("liquidations_dir", "liquidations")

    def derived_dir(self) -> Path:
        return self.storage_dir("derived_dir", "derived")

    def coverage_path(self) -> Path:
        p = Path(self.storage.get("coverage_file", "coverage.json"))
        return p if p.is_absolute() else self.storage_root() / p

    def metadata_path(self) -> Path:
        p = Path(self.storage.get("metadata_file", "metadata.json"))
        return p if p.is_absolute() else self.storage_root() / p

    def ledger_path(self) -> Path:
        return self.artifacts_dir / self.ledger_file

    def outcomes_path(self) -> Path:
        return self.artifacts_dir / self.outcomes_file

    def experiments_dir(self) -> Path:
        return self.artifacts_dir / self.experiments_subdir

    def ensure_dirs(self) -> None:
        for p in [self.storage_root(), self.snapshots_dir(), self.depth_updates_dir(), self.trades_dir(), self.liquidations_dir(), self.derived_dir(), self.artifacts_dir, self.experiments_dir()]:
            p.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "symbol": self.symbol,
            "exchange": self.exchange,
            "bar_minutes": self.bar_minutes,
            "primary_horizon": self.primary_horizon,
            "horizons": self.horizon_bars,
            "collector": self.collector,
            "features": self.features,
            "targets": self.targets,
            "score": self.score,
            "models": self.models,
            "enabled_models": list(self.enabled_models),
            "walk_forward": self.walk_forward,
            "evaluation": self.evaluation,
            "storage": self.storage,
            "runtime": self.runtime,
            "artifacts_dir": str(self.artifacts_dir),
            "ledger_file": self.ledger_file,
            "outcomes_file": self.outcomes_file,
            "config_hash": self.config_hash(),
        }


def settings_from_mapping(raw: Mapping[str, Any], *, base_dir: Path | None = None) -> LiquidityIntelligenceSettings:
    if "liquidity_intelligence" in raw and isinstance(raw.get("liquidity_intelligence"), Mapping):
        root = _mapping(raw.get("liquidity_intelligence"), "liquidity_intelligence")
    else:
        root = _mapping(raw, "liquidity_intelligence")
    enabled = _as_bool(root.get("enabled", True), "enabled")
    symbol = _as_str(root.get("symbol", "BTCUSDT"), "symbol")
    exchange = _as_str(root.get("exchange", "binance_usd_m_futures"), "exchange")
    bar_minutes = _as_int(root.get("bar_minutes", 15), "bar_minutes", min_value=1)
    horizons = _parse_horizons(root.get("horizons", {h.label: h.bars for h in DEFAULT_HORIZONS}))
    primary = _as_str(root.get("primary_horizon", "6h"), "primary_horizon")
    _require(primary in {h.label for h in horizons}, f"liquidity_intelligence.primary_horizon {primary!r} not in horizons")

    collector = _mapping(root.get("collector", {}), "collector")
    collector.setdefault("rest_base_url", "https://fapi.binance.com")
    collector.setdefault("ws_base_url", "wss://fstream.binance.com/stream")
    collector.setdefault("depth_stream", f"{symbol.lower()}@depth@100ms")
    collector.setdefault("trade_stream", f"{symbol.lower()}@aggTrade")
    collector.setdefault("mark_stream", f"{symbol.lower()}@markPrice@1s")
    collector.setdefault("liquidation_stream", f"{symbol.lower()}@forceOrder")
    collector.setdefault("snapshot_limit", 1000)
    collector.setdefault("snapshot_interval_s", 60)
    collector.setdefault("feature_interval_s", 60)
    collector.setdefault("open_interest_poll_s", 60)
    collector.setdefault("funding_poll_s", 300)
    collector.setdefault("reconnect_delay_s", 5)
    collector.setdefault("max_reconnect_delay_s", 60)
    collector.setdefault("stale_after_s", 30)
    collector.setdefault("max_book_levels", 200)
    collector.setdefault("depth_bps_levels", [1, 5, 10, 25])

    features = _mapping(root.get("features", {}), "features")
    features.setdefault("atr_period", 14)
    features.setdefault("rolling_windows_s", [60, 300, 900, 3600])
    features.setdefault("large_trade_quantile", 0.99)
    features.setdefault("large_trade_lookback", 500)
    features.setdefault("impact_order_sizes_usdt", [10000, 50000, 100000, 250000, 500000, 1000000])

    targets = _mapping(root.get("targets", {}), "targets")
    targets.setdefault("spread_expansion_bps_threshold", 1.0)
    targets.setdefault("liquidity_deterioration_pct", 0.20)
    targets.setdefault("depletion_prob_threshold", 0.5)
    targets.setdefault("cascade_liq_count_threshold", 5)
    targets.setdefault("cascade_notional_usdt_threshold", 1000000.0)
    targets.setdefault("large_trade_intensity_quantile", 0.95)

    score = _mapping(root.get("score", {}), "score")
    score.setdefault("weights", {
        "spread_bps": 0.25, "total_depth": 0.20, "imbalance_abs": 0.10,
        "replenishment": 0.15, "deterioration": 0.15, "execution_cost_bps": 0.15,
    })
    score.setdefault("regime_thresholds", {"high": 75, "normal": 50, "low": 25})

    models = _mapping(root.get("models", {}), "models")
    enabled_models = tuple(m for m in MODEL_ORDER if bool(models.get(m, {}).get("enabled", m in ("baseline", "rolling", "ridge", "random_forest"))))
    if not enabled_models:
        enabled_models = ("baseline", "rolling")

    walk_forward = _mapping(root.get("walk_forward", {}), "walk_forward")
    walk_forward.setdefault("initial_train_rows", 2000)
    walk_forward.setdefault("min_train_rows", 500)
    walk_forward.setdefault("train_window", "expanding")
    walk_forward.setdefault("max_train_rows", None)
    walk_forward.setdefault("forecast_every_rows", 15)
    walk_forward.setdefault("refit_every_rows", 60)
    walk_forward.setdefault("max_origins", 200)
    walk_forward.setdefault("embargo_rows", None)
    walk_forward.setdefault("calibration_fraction", 0.2)

    evaluation = _mapping(root.get("evaluation", {}), "evaluation")
    evaluation.setdefault("min_samples", 30)

    storage = _mapping(root.get("storage", {}), "storage")
    storage.setdefault("root", "data/liquidity")
    storage.setdefault("snapshots_dir", "snapshots")
    storage.setdefault("depth_updates_dir", "depth_updates")
    storage.setdefault("trades_dir", "trades")
    storage.setdefault("liquidations_dir", "liquidations")
    storage.setdefault("derived_dir", "derived")
    storage.setdefault("coverage_file", "coverage.json")
    storage.setdefault("metadata_file", "metadata.json")

    runtime = _mapping(root.get("runtime", {}), "runtime")
    runtime.setdefault("on_model_failure", "continue")
    runtime.setdefault("auto_refresh_window_rows", 5000)

    artifacts_dir = Path(root.get("artifacts_dir", "outputs/liquidity_intelligence"))
    if not artifacts_dir.is_absolute():
        artifacts_dir = (Path.cwd() / artifacts_dir).resolve()

    return LiquidityIntelligenceSettings(
        enabled=enabled,
        symbol=symbol,
        exchange=exchange,
        bar_minutes=bar_minutes,
        primary_horizon=primary,
        horizons=horizons,
        collector=collector,
        features=features,
        targets=targets,
        score=score,
        models={k: _mapping(v, f"models.{k}") if isinstance(v, Mapping) else {} for k, v in models.items()},
        enabled_models=enabled_models,
        walk_forward=walk_forward,
        evaluation=evaluation,
        storage=storage,
        runtime=runtime,
        artifacts_dir=artifacts_dir,
        ledger_file=str(root.get("ledger_file", "forecasts.parquet")),
        outcomes_file=str(root.get("outcomes_file", "outcomes.parquet")),
        experiments_subdir=str(root.get("experiments_subdir", "experiments")),
        raw=dict(root),
    )


def settings_from_config(cfg: Config | None = None) -> LiquidityIntelligenceSettings:
    cfg = cfg or load_config()
    try:
        liq = cfg.get("liquidity_intelligence", {})
    except Exception:
        raw = getattr(cfg, "raw", None)
        liq = raw.get("liquidity_intelligence", {}) if isinstance(raw, Mapping) else {}
    if not isinstance(liq, Mapping):
        liq = {}
    return settings_from_mapping({"liquidity_intelligence": liq})
