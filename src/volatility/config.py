"""Configuration for the volatility-forecasting subsystem.

The whole subsystem is driven by the ``volatility_forecast:`` block in
``config/default.yaml``.  Nothing in this module ever *writes* that file: the
defaults below are only used when a key is missing, and every value that is
accepted is validated with an error that names the field and the offending value.

Why a separate settings object
------------------------------
The rest of the project uses dotted ``Config`` access.  Forecast code needs
typed values (horizon labels -> bar counts, annualisation, bootstrap settings)
and those values are used in every metric, so resolving them once -- and
refusing to run with a malformed block -- is safer than sprinkling
``int(cfg.get(...))`` calls through the engine.

Units
-----
* returns are one-bar log returns, ``r_t = log(close_t / close_{t-1})``;
* variance is in ``return^2`` (a fraction squared), not percent;
* a cumulative target over ``h`` bars is the sum of ``h`` squared returns;
* volatility is the square root of variance (a fraction, not a percent);
* annualisation multiplies the *per-bar* variance by ``bars_per_year`` before
  taking the square root.  For a cumulative h-bar forecast that is
  ``sqrt(RV_h / h * bars_per_year)``.

Every table and chart in the UI labels these units explicitly.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..config import Config, load_config, resolve_path

#: Model ids in the order the volatility spec asks for them.
MODEL_ORDER: Tuple[str, ...] = (
    "historical",
    "rolling_std",
    "garch",
    "egarch",
    "gjr_garch",
    "figarch",
    "har_rv",
    "har_rv_regime",
    "realized_ensemble",
    "direction_logit",
    "spike_classifier",
    "contraction_classifier",
    "regime_classifier",
    "lstm",
    "ensemble",
)

MODEL_LABELS: Dict[str, str] = {
    "historical": "Historical volatility (baseline)",
    "rolling_std": "Rolling std baseline",
    "garch": "GARCH(1,1)",
    "egarch": "EGARCH(1,1,1)",
    "gjr_garch": "GJR-GARCH",
    "figarch": "FIGARCH(1,d,1) (optional)",
    "har_rv": "HAR-RV",
    "har_rv_regime": "HAR-RV + causal HMM",
    "realized_ensemble": "Realized-estimator ensemble",
    "direction_logit": "Direction probability (logit)",
    "spike_classifier": "Spike probability (logit)",
    "contraction_classifier": "Contraction probability (logit)",
    "regime_classifier": "Volatility regime classifier",
    "lstm": "LSTM (optional)",
    "ensemble": "Validation-weighted ensemble",
}

REQUIRED_HORIZONS: Tuple[str, ...] = ("15m", "30m", "1h", "2h", "4h", "6h", "12h", "24h")
PRIMARY_HORIZON_DEFAULT = "6h"
VOL_REGIME_CLASSES: Tuple[str, ...] = ("LOW", "MEDIUM", "HIGH", "EXTREME")


class VolatilityConfigError(ValueError):
    """A malformed ``volatility_forecast`` block, with a field-specific message."""


@dataclass(frozen=True)
class Horizon:
    label: str
    bars: int

    @property
    def hours(self) -> float:
        return float(self.bars) * 0.25


@dataclass
class VolatilitySettings:
    """Resolved, validated volatility settings."""

    symbol: str
    timeframe: str
    bar_minutes: int
    horizons: Tuple[Horizon, ...]
    primary_horizon: str
    annualization_bars: float
    require_regular_spacing: bool
    max_gap_bars: int
    har_windows: Tuple[int, ...]
    realized_vol_window: int
    min_history_bars: int
    baseline_lookback: int
    garch: Dict[str, Any]
    gjr: Dict[str, Any]
    har: Dict[str, Any]
    regime: Dict[str, Any]
    walk_forward: Dict[str, Any]
    evaluation: Dict[str, Any]
    realized: Dict[str, Any] = field(default_factory=dict)
    egarch: Dict[str, Any] = field(default_factory=dict)
    figarch: Dict[str, Any] = field(default_factory=dict)
    direction: Dict[str, Any] = field(default_factory=dict)
    spike: Dict[str, Any] = field(default_factory=dict)
    contraction: Dict[str, Any] = field(default_factory=dict)
    regime_classification: Dict[str, Any] = field(default_factory=dict)
    vol_of_vol: Dict[str, Any] = field(default_factory=dict)
    intraday: Dict[str, Any] = field(default_factory=dict)
    asymmetry: Dict[str, Any] = field(default_factory=dict)
    long_memory: Dict[str, Any] = field(default_factory=dict)
    ensemble: Dict[str, Any] = field(default_factory=dict)
    artifacts_dir: Path = field(default_factory=lambda: Path('outputs/volatility_forecast'))
    ledger_file: str = 'ledger.parquet'
    evaluations_file: str = 'evaluations.parquet'
    experiments_subdir: str = 'experiments'
    runtime: Dict[str, Any] = field(default_factory=dict)
    auto_refresh_window_bars: int = 15000
    auto_refresh_on_load: bool = False
    enabled_models: Tuple[str, ...] = field(default_factory=tuple)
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
            if h.label == label:
                return h
        raise KeyError(f"Unknown horizon {label!r}; configured: {[h.label for h in self.horizons]}")

    def horizon_for_bars(self, bars: int) -> Optional[Horizon]:
        for h in self.horizons:
            if h.bars == int(bars):
                return h
        return None

    def config_hash(self) -> str:
        """Stable hash of the *resolved* volatility configuration (not the file)."""
        payload = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": [[h.label, h.bars] for h in self.horizons],
            "primary_horizon": self.primary_horizon,
            "annualization_bars": self.annualization_bars,
            "har_windows": list(self.har_windows),
            "realized_vol_window": self.realized_vol_window,
            "min_history_bars": self.min_history_bars,
            "baseline_lookback": self.baseline_lookback,
            "garch": self.garch,
            "gjr": self.gjr,
            "egarch": self.egarch,
            "figarch": self.figarch,
            "har": self.har,
            "regime": self.regime,
            "walk_forward": self.walk_forward,
            "evaluation": self.evaluation,
            "realized": self.realized,
            "direction": self.direction,
            "spike": self.spike,
            "contraction": self.contraction,
            "regime_classification": self.regime_classification,
            "vol_of_vol": self.vol_of_vol,
            "intraday": self.intraday,
            "asymmetry": self.asymmetry,
            "long_memory": self.long_memory,
            "ensemble": self.ensemble,
            "auto_refresh_window_bars": self.auto_refresh_window_bars,
            "enabled_models": list(self.enabled_models),
        }
        blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def ledger_path(self) -> Path:
        return self.artifacts_dir / self.ledger_file

    def evaluations_path(self) -> Path:
        return self.artifacts_dir / self.evaluations_file

    def experiments_dir(self) -> Path:
        return self.artifacts_dir / self.experiments_subdir

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "bar_minutes": self.bar_minutes,
            "horizons": {h.label: h.bars for h in self.horizons},
            "primary_horizon": self.primary_horizon,
            "annualization_bars": self.annualization_bars,
            "har_windows": list(self.har_windows),
            "realized_vol_window": self.realized_vol_window,
            "min_history_bars": self.min_history_bars,
            "baseline_lookback": self.baseline_lookback,
            "garch": dict(self.garch),
            "gjr": dict(self.gjr),
            "egarch": dict(self.egarch),
            "figarch": dict(self.figarch),
            "har": dict(self.har),
            "regime": dict(self.regime),
            "walk_forward": dict(self.walk_forward),
            "evaluation": dict(self.evaluation),
            "realized": dict(self.realized),
            "direction": dict(self.direction),
            "spike": dict(self.spike),
            "contraction": dict(self.contraction),
            "regime_classification": dict(self.regime_classification),
            "vol_of_vol": dict(self.vol_of_vol),
            "intraday": dict(self.intraday),
            "asymmetry": dict(self.asymmetry),
            "long_memory": dict(self.long_memory),
            "ensemble": dict(self.ensemble),
            "auto_refresh_window_bars": self.auto_refresh_window_bars,
            "auto_refresh_on_load": self.auto_refresh_on_load,
            "artifacts_dir": str(self.artifacts_dir),
            "enabled_models": list(self.enabled_models),
        }


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------
def _as_int(value: Any, field_name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise VolatilityConfigError(
            f"volatility_forecast.{field_name} must be an integer, got {value!r}"
        )
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise VolatilityConfigError(
            f"volatility_forecast.{field_name} must be an integer, got {value!r}"
        ) from None
    if isinstance(value, float) and not float(value).is_integer():
        raise VolatilityConfigError(
            f"volatility_forecast.{field_name} must be a whole number, got {value!r}"
        )
    if minimum is not None and out < minimum:
        raise VolatilityConfigError(
            f"volatility_forecast.{field_name} must be >= {minimum}, got {out}"
        )
    return out


def _as_float(value: Any, field_name: str, *, minimum: Optional[float] = None) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise VolatilityConfigError(
            f"volatility_forecast.{field_name} must be numeric, got {value!r}"
        ) from None
    if not (out == out) or out in (float("inf"), float("-inf")):
        raise VolatilityConfigError(
            f"volatility_forecast.{field_name} must be finite, got {value!r}"
        )
    if minimum is not None and out < minimum:
        raise VolatilityConfigError(
            f"volatility_forecast.{field_name} must be >= {minimum}, got {out}"
        )
    return out


def _as_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false", "yes", "no"}:
        return value.strip().lower() in {"true", "yes"}
    raise VolatilityConfigError(
        f"volatility_forecast.{field_name} must be true/false, got {value!r}"
    )


def _mapping(value: Any, field_name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise VolatilityConfigError(
            f"volatility_forecast.{field_name} must be a mapping, got {type(value).__name__}"
        )
    return dict(value)


def _bar_minutes(timeframe: str) -> int:
    import pandas as pd

    from ..data_loader import freq_to_timedelta

    try:
        delta = freq_to_timedelta(str(timeframe))
    except Exception as exc:  # pragma: no cover - bad user alias
        raise VolatilityConfigError(
            f"volatility_forecast.timeframe {timeframe!r} is not a pandas frequency: {exc}"
        ) from exc
    minutes = int(delta / pd.Timedelta(minutes=1))
    if minutes <= 0:
        raise VolatilityConfigError(
            f"volatility_forecast.timeframe {timeframe!r} resolves to {minutes} minutes"
        )
    return minutes


#: Sensible defaults.  They mirror ``config/default.yaml``; the YAML block is the
#: documented source of truth and these only fill gaps in older configs.
DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "symbol": "BTCUSDT",
    "timeframe": "15m",
    "horizons_bars": {"15m": 1, "30m": 2, "1h": 4, "2h": 8, "4h": 16, "6h": 24, "12h": 48, "24h": 96},
    "primary_horizon": "6h",
    "annualization_bars": 365.0 * 24.0 * 4.0,
    "data": {"require_regular_spacing": True, "max_gap_bars": 4},
    "features": {
        "har_windows_bars": [4, 24, 96],
        "realized_vol_window_bars": 96,
        "min_history_bars": 512,
    },
    "baseline": {"lookback_bars": 96},
    "realized": {
        "estimators": ["close", "bipower", "parkinson", "garman_klass", "rogers_satchell"],
        "primary": "close",
        "quarticity_window_bars": 96,
        "min_estimator_coverage": 0.8,
    },
    "garch": {
        "enabled": True,
        "p": 1,
        "q": 1,
        "mean": "Constant",
        "dist": "normal",
        "scaling": "percent",
        "min_observations": 500,
    },
    "gjr_garch": {"enabled": True, "o": 1},
    "egarch": {"enabled": False, "p": 1, "o": 1, "q": 1, "dist": "normal"},
    "figarch": {"enabled": False, "p": 1, "q": 1, "dist": "normal", "truncation": 1000},
    "figarch": {"enabled": False, "p": 1, "q": 1, "power": 1.0},
    "har": {"enabled": True, "ridge_lambda": 1.0e-6, "min_train_rows": 512},
    "regime": {
        "enabled": True,
        "n_components": 4,
        "covariance_type": "full",
        "n_iter": 150,
        "n_init": 2,
        "burnin_bars": 1500,
        "refit_every_bars": None,
        "include_age": True,
        "probability_floor": 1.0e-6,
    },
    "direction": {
        "enabled": True,
        "neutral_band_bps": 5.0,
        "model": "logistic",
        "calibration": "none",
        "min_train_rows": 512,
    },
    "spike": {
        "enabled": True,
        "quantile": 0.95,
        "min_history": 200,
        "min_train_rows": 512,
    },
    "contraction": {
        "enabled": True,
        "quantile": 0.20,
        "min_history": 200,
        "min_train_rows": 512,
    },
    "regime_classification": {
        "enabled": True,
        "classes": ["LOW", "MEDIUM", "HIGH", "EXTREME"],
        "quantiles": [0.5, 0.75, 0.9],
        "min_train_rows": 512,
    },
    "vol_of_vol": {"enabled": True, "window_bars": 96},
    "intraday": {"enabled": True, "include_hour": True, "include_dow": False},
    "asymmetry": {"enabled": True, "leverage_lags": [1, 4, 24]},
    "long_memory": {"enabled": True, "acf_lags": [1, 4, 24, 96], "hurst_window_bars": 672},
    "ensemble": {
        "enabled": True,
        "method": "validation_weighted",
        "min_validation_samples": 30,
        "weight_metric": "qlike",
    },
    "lstm": {"enabled": False, "kind": "lstm", "seq_len": 24, "hidden": 16, "epochs": 30, "patience": 5},
    "direction": {"enabled": False, "min_train_rows": 512, "neutral_band": 0.0},
    "spike": {"enabled": False, "quantile": 0.95, "min_history": 200, "min_train_rows": 512},
    "contraction": {"enabled": False, "quantile": 0.20, "min_history": 200, "min_train_rows": 512},
    "regime_classification": {"enabled": False, "classes": ["LOW", "MEDIUM", "HIGH", "EXTREME"], "quantiles": [0.5, 0.75, 0.9], "min_train_rows": 512},
    "vol_of_vol": {"enabled": True, "window_bars": 96},
    "intraday": {"enabled": True},
    "asymmetry": {"enabled": True, "lags": [1, 2, 4, 8]},
    "long_memory": {"enabled": True, "acf_lags": [1, 4, 24, 96]},
    "ensemble": {"enabled": False, "weighting": "validation", "min_component_samples": 30},
"walk_forward": {
        "initial_train_bars": 4000,
        "min_train_bars": 1000,
        "train_window": "expanding",
        "max_train_bars": None,
        "refit_every_bars": 672,
        "forecast_every_bars": 24,
        "max_origins": 400,
        "warmup_bars": 512,
    },
    "evaluation": {
        "min_samples": 30,
        "qlike_epsilon": 1.0e-12,
        "bootstrap_reps": 1000,
        "bootstrap_block_bars": 24,
        "seed": 42,
        "volatility_level_bins": 3,
        "min_relative_improvement": 0.02,
        "quantile_low": 0.1,
        "quantile_high": 0.9,
    },
    "artifacts": {
        "dir": "outputs/volatility_forecast",
        "ledger_file": "ledger.parquet",
        "evaluations_file": "evaluations.parquet",
        "experiments_subdir": "experiments",
    },
    "runtime": {"max_seconds": 1800, "on_model_failure": "continue"},
}


def _deep_fill(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in base.items()}
    for key, value in (override or {}).items():
        if isinstance(out.get(key), Mapping) and isinstance(value, Mapping):
            out[key] = _deep_fill(out[key], value)  # type: ignore[arg-type]
        else:
            out[key] = value
    return out


def settings_from_config(cfg: Optional[Config] = None) -> VolatilitySettings:
    """Resolve and validate the ``volatility_forecast`` block."""
    if cfg is None:
        cfg = load_config()
    raw = cfg.section("volatility_forecast") if hasattr(cfg, "section") else {}
    block = _deep_fill(DEFAULTS, dict(raw or {}))

    enabled = _as_bool(block.get("enabled", True), "enabled")
    symbol = str(block.get("symbol") or "BTCUSDT").strip()
    timeframe = str(block.get("timeframe") or "15m").strip()
    bar_minutes = _bar_minutes(timeframe)

    horizons_raw = block.get("horizons_bars")
    if not isinstance(horizons_raw, Mapping) or not horizons_raw:
        raise VolatilityConfigError(
            "volatility_forecast.horizons_bars must be a non-empty mapping of "
            "label -> bars, e.g. {6h: 24}"
        )
    normalized_h = {str(k).strip().lower(): v for k, v in horizons_raw.items()}
    required = ("15m","30m","1h","2h","4h","6h","12h","24h")
    missing_required = [h for h in required if h not in normalized_h]
    if missing_required:
        raise VolatilityConfigError(f"volatility_forecast.horizons_bars missing required horizons: {missing_required}")
    # Reject duplicate bar mappings in the provided mapping before canonical normalization.
    seen_bars_raw: set[int] = set()
    for label, bars in normalized_h.items():
        hbars = _as_int(bars, f"horizons_bars.{label}", minimum=1)
        if hbars in seen_bars_raw:
            raise VolatilityConfigError(
                f"volatility_forecast.horizons_bars maps two labels to {hbars} bars; use one label per horizon"
            )
        seen_bars_raw.add(hbars)
    horizons: List[Horizon] = []
    for label in required:
        hbars = _as_int(normalized_h[label], f"horizons_bars.{label}", minimum=1)
        horizons.append(Horizon(label=label, bars=hbars))
    horizons.sort(key=lambda h: h.bars)
    block["horizons_bars"] = {h.label: h.bars for h in horizons}

    primary = str(block.get("primary_horizon") or "6h").strip().lower()
    if primary not in required:
        raise VolatilityConfigError(
            f"volatility_forecast.primary_horizon {primary!r} is not one of {list(required)}"
        )

    data_cfg = _mapping(block.get("data"), "data")
    feat_cfg = _mapping(block.get("features"), "features")
    wf_cfg = _mapping(block.get("walk_forward"), "walk_forward")
    eval_cfg = _mapping(block.get("evaluation"), "evaluation")
    art_cfg = _mapping(block.get("artifacts"), "artifacts")
    runtime = _mapping(block.get("runtime"), "runtime")
    baseline = _mapping(block.get("baseline"), "baseline")
    garch = _mapping(block.get("garch"), "garch")
    gjr = _mapping(block.get("gjr_garch"), "gjr_garch")
    har = _mapping(block.get("har"), "har")
    regime = _mapping(block.get("regime"), "regime")
    realized = _mapping(block.get("realized"), "realized")
    egarch = _mapping(block.get("egarch"), "egarch")
    figarch = _mapping(block.get("figarch"), "figarch")
    direction = _mapping(block.get("direction"), "direction")
    spike = _mapping(block.get("spike"), "spike")
    contraction = _mapping(block.get("contraction"), "contraction")
    regime_classification = _mapping(block.get("regime_classification"), "regime_classification")
    vol_of_vol = _mapping(block.get("vol_of_vol"), "vol_of_vol")
    intraday = _mapping(block.get("intraday"), "intraday")
    asymmetry = _mapping(block.get("asymmetry"), "asymmetry")
    long_memory = _mapping(block.get("long_memory"), "long_memory")
    ensemble = _mapping(block.get("ensemble"), "ensemble")

    har_windows = feat_cfg.get("har_windows_bars")
    if not isinstance(har_windows, Sequence) or isinstance(har_windows, (str, bytes)) or not har_windows:
        raise VolatilityConfigError(
            "volatility_forecast.features.har_windows_bars must be a non-empty list of bar counts"
        )
    har_windows_int = tuple(
        _as_int(w, f"features.har_windows_bars[{i}]", minimum=2)
        for i, w in enumerate(har_windows)
    )
    if len(set(har_windows_int)) != len(har_windows_int):
        raise VolatilityConfigError(
            "volatility_forecast.features.har_windows_bars contains duplicate windows"
        )

    max_h = max(h.bars for h in horizons)
    warmup = _as_int(wf_cfg.get("warmup_bars"), "walk_forward.warmup_bars", minimum=2)
    min_train = _as_int(wf_cfg.get("min_train_bars"), "walk_forward.min_train_bars", minimum=2)
    initial_train = _as_int(
        wf_cfg.get("initial_train_bars"), "walk_forward.initial_train_bars", minimum=2
    )
    if initial_train < min_train:
        raise VolatilityConfigError(
            f"volatility_forecast.walk_forward.initial_train_bars ({initial_train}) must be >= "
            f"min_train_bars ({min_train})"
        )
    feature_warmup = max(max(har_windows_int), _as_int(
        feat_cfg.get("realized_vol_window_bars"),
        "features.realized_vol_window_bars",
        minimum=2,
    ))
    required_start = max(warmup, feature_warmup, min_train) + max_h
    if initial_train < required_start:
        raise VolatilityConfigError(
            f"volatility_forecast.walk_forward.initial_train_bars ({initial_train}) leaves no "
            f"usable training rows: warm-up/feature history ({max(warmup, feature_warmup, min_train)}) "
            f"plus the largest horizon ({max_h}) needs at least {required_start}"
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
        raise VolatilityConfigError(
            "volatility_forecast.walk_forward.train_window must be 'expanding' or 'fixed', "
            f"got {train_window!r}"
        )
    max_train = wf_cfg.get("max_train_bars")
    if max_train in (None, "", "null"):
        max_train_bars = None
    else:
        max_train_bars = _as_int(max_train, "walk_forward.max_train_bars", minimum=10)
        if train_window == "fixed" and max_train_bars is None:
            raise VolatilityConfigError(
                "volatility_forecast.walk_forward.train_window='fixed' requires max_train_bars"
            )

    # Model toggles.
    enabled_models: List[str] = ["historical"]  # mandatory comparator
    rolling_std_cfg = _mapping(block.get("rolling_std", block.get("baseline")), "baseline")
    if _as_bool(rolling_std_cfg.get("enabled", True), "baseline.enabled"):
        enabled_models.append("rolling_std")
    if _as_bool(garch.get("enabled", True), "garch.enabled"):
        enabled_models.append("garch")
    if _as_bool(egarch.get("enabled", False), "egarch.enabled"):
        enabled_models.append("egarch")
    if _as_bool(gjr.get("enabled", True), "gjr_garch.enabled"):
        enabled_models.append("gjr_garch")
    if _as_bool(figarch.get("enabled", False), "figarch.enabled"):
        enabled_models.append("figarch")
    if _as_bool(har.get("enabled", True), "har.enabled"):
        enabled_models.append("har_rv")
    regime_on = _as_bool(regime.get("enabled", True), "regime.enabled")
    if regime_on:
        enabled_models.append("har_rv_regime")
    if _as_bool(direction.get("enabled", False), "direction.enabled"):
        enabled_models.append("direction_logit")
    if _as_bool(spike.get("enabled", False), "spike.enabled"):
        enabled_models.append("spike_classifier")
    if _as_bool(contraction.get("enabled", False), "contraction.enabled"):
        enabled_models.append("contraction_classifier")
    if _as_bool(regime_classification.get("enabled", False), "regime_classification.enabled"):
        enabled_models.append("regime_classifier")
    if _as_bool(ensemble.get("enabled", False), "ensemble.enabled"):
        enabled_models.append("ensemble")
    lstm_cfg = _mapping(block.get("lstm"), "lstm")
    if _as_bool(lstm_cfg.get("enabled", False), "lstm.enabled"):
        enabled_models.append("lstm")
    # de-duplicate while preserving order
    deduped: List[str] = []
    for mid in enabled_models:
        if mid not in deduped:
            deduped.append(mid)
    enabled_models = deduped
    unknown = [m for m in enabled_models if m not in MODEL_ORDER]
    if unknown:
        raise VolatilityConfigError(f"unknown volatility model ids: {unknown}")

    for name, sub, prefix in (("p", garch, "garch"), ("q", garch, "garch"), ("o", gjr, "gjr_garch"), ("p", egarch, "egarch"), ("o", egarch, "egarch"), ("q", egarch, "egarch"), ("p", figarch, "figarch"), ("q", figarch, "figarch")):
        _as_int(sub.get(name, 1), f"{prefix}.{name}", minimum=0)

    _as_int(eval_cfg.get("bootstrap_reps"), "evaluation.bootstrap_reps", minimum=0)
    _as_int(eval_cfg.get("bootstrap_block_bars"), "evaluation.bootstrap_block_bars", minimum=1)
    _as_int(eval_cfg.get("min_samples"), "evaluation.min_samples", minimum=1)
    _as_int(eval_cfg.get("volatility_level_bins"), "evaluation.volatility_level_bins", minimum=2)
    _as_float(eval_cfg.get("qlike_epsilon"), "evaluation.qlike_epsilon", minimum=0.0)
    _as_float(
        eval_cfg.get("min_relative_improvement"), "evaluation.min_relative_improvement", minimum=0.0
    )
    _as_float(runtime.get("max_seconds"), "runtime.max_seconds", minimum=1.0)
    auto_refresh_window_bars = _as_int(
        runtime.get("auto_refresh_window_bars", 15000),
        "runtime.auto_refresh_window_bars",
        minimum=512,
    )
    auto_refresh_on_load = _as_bool(
        runtime.get("auto_refresh_on_load", False),
        "runtime.auto_refresh_on_load",
    )
    failure_policy = str(runtime.get("on_model_failure") or "continue").lower()
    if failure_policy not in {"continue", "fail"}:
        raise VolatilityConfigError(
            "volatility_forecast.runtime.on_model_failure must be 'continue' or 'fail', "
            f"got {failure_policy!r}"
        )

    artifacts_dir_raw = str(art_cfg.get("dir") or "outputs/volatility_forecast")
    # Tests and reproducible side-by-side runs can redirect the ledger without touching
    # config/default.yaml.
    import os

    artifacts_dir_raw = os.environ.get("QUANTNET_VOLATILITY_DIR", artifacts_dir_raw)
    artifacts_dir = Path(resolve_path(artifacts_dir_raw))

    settings = VolatilitySettings(
        symbol=symbol,
        timeframe=timeframe,
        bar_minutes=bar_minutes,
        horizons=tuple(horizons),
        primary_horizon=primary,
        annualization_bars=_as_float(
            block.get("annualization_bars"), "annualization_bars", minimum=1.0
        ),
        require_regular_spacing=_as_bool(
            data_cfg.get("require_regular_spacing", True), "data.require_regular_spacing"
        ),
        max_gap_bars=_as_int(data_cfg.get("max_gap_bars", 4), "data.max_gap_bars", minimum=1),
        har_windows=har_windows_int,
        realized_vol_window=_as_int(
            feat_cfg.get("realized_vol_window_bars"),
            "features.realized_vol_window_bars",
            minimum=2,
        ),
        min_history_bars=_as_int(
            feat_cfg.get("min_history_bars"), "features.min_history_bars", minimum=2
        ),
        baseline_lookback=_as_int(
            baseline.get("lookback_bars", 96), "baseline.lookback_bars", minimum=2
        ),
        garch=garch,
        gjr=gjr,
        har=har,
        regime=regime,
        walk_forward={
            **wf_cfg,
            "refit_every_bars": refit_every,
            "forecast_every_bars": forecast_every,
            "max_train_bars": max_train_bars,
            "train_window": train_window,
        },
        evaluation=eval_cfg,
        artifacts_dir=artifacts_dir,
        ledger_file=str(art_cfg.get("ledger_file") or "ledger.parquet"),
        evaluations_file=str(art_cfg.get("evaluations_file") or "evaluations.parquet"),
        experiments_subdir=str(art_cfg.get("experiments_subdir") or "experiments"),
        runtime={
            **runtime,
            "on_model_failure": failure_policy,
            "auto_refresh_on_load": auto_refresh_on_load,
        },
        auto_refresh_window_bars=auto_refresh_window_bars,
        auto_refresh_on_load=auto_refresh_on_load,
        enabled_models=tuple(enabled_models),
        realized=realized,
        egarch=egarch,
        figarch=figarch,
        direction=direction,
        spike=spike,
        contraction=contraction,
        regime_classification=regime_classification,
        vol_of_vol=vol_of_vol,
        intraday=intraday,
        asymmetry=asymmetry,
        long_memory=long_memory,
        ensemble=ensemble,
        raw=block,
    )
    if not enabled:
        # Kept as a flag rather than raising: the page shows "disabled in config".
        settings.raw["_enabled"] = False
    else:
        settings.raw["_enabled"] = True
    return settings


def settings_are_enabled(settings: VolatilitySettings) -> bool:
    return bool(settings.raw.get("_enabled", True))


def model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)

