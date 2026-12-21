"""Shared direction-consensus logic for the dashboard and the hourly job.

This module deliberately has no Streamlit dependency: the page and the scheduled
script must compute the *same* reading from the same causal inputs.  Every component
is evaluated on a trailing window only, so no future candle can leak into a signal.

The output is a consensus display, not a trading system and not financial advice.
No position, PnL or backtest is computed here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, Config, load_config
from .hsmm import HSMM, HSMMConfig
from .online_detector import RegimeDetector
from .trend_intelligence.config import settings_from_config
from .trend_intelligence.reporting import current_state

DIRECTIONS: Sequence[str] = ("BULL", "BEAR", "SIDEWAYS")
DEFAULT_HSMM_BARS = 3000

_REGIME_DIRECTIONS = {
    "BULL": "BULL",
    "BULLISH": "BULL",
    "UPTREND": "BULL",
    "UP": "BULL",
    "BEAR": "BEAR",
    "BEARISH": "BEAR",
    "DOWNTREND": "BEAR",
    "DOWN": "BEAR",
    "SIDEWAYS": "SIDEWAYS",
    "NEUTRAL": "SIDEWAYS",
    "RANGE": "SIDEWAYS",
    "RANGING": "SIDEWAYS",
    "HIGH_VOL": "SIDEWAYS",
    "LOW_VOL": "SIDEWAYS",
}

_TREND_DIRECTIONS = {
    "BULL": "BULL",
    "BULLISH": "BULL",
    "UP": "BULL",
    "BEAR": "BEAR",
    "BEARISH": "BEAR",
    "DOWN": "BEAR",
    "SIDEWAYS": "SIDEWAYS",
    "NEUTRAL": "SIDEWAYS",
    "RANGING": "SIDEWAYS",
    "RANGE": "SIDEWAYS",
    "FLAT": "SIDEWAYS",
}

_DEFAULT_HORIZONS = (1, 4, 8, 12, 24, 48, 96)
_BASE_HSMM_STATES = ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL", "HIGH_VOL")


def direction_from_regime_key(key: Any) -> Optional[str]:
    """Map a QuantNet regime key to BULL / BEAR / SIDEWAYS.

    Volatility-only regimes carry no directional claim, so ``HIGH_VOL`` and
    ``LOW_VOL`` intentionally become ``SIDEWAYS``.  Unknown keys return ``None``
    rather than silently inventing a direction.
    """
    if key is None:
        return None
    text = str(key).strip().upper()
    return _REGIME_DIRECTIONS.get(text)


def normalize_trend_direction(value: Any) -> Optional[str]:
    """Map Trend Intelligence's direction vocabulary to the three-way consensus."""
    if value is None:
        return None
    text = str(value).strip().upper()
    return _TREND_DIRECTIONS.get(text)


def _as_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _jsonish(value: Any) -> Any:
    """Turn numpy/pandas scalars into primitives safe for JSON and st.cache_data."""
    if isinstance(value, Mapping):
        return {str(k): _jsonish(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonish(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        out = float(value)
        return out if np.isfinite(out) else None
    if value is None or isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _cfg_get(cfg: Any, dotted: str, default: Any = None) -> Any:
    """Read a dotted key from a Config or a plain nested mapping."""
    if hasattr(cfg, "get") and hasattr(cfg, "section"):
        return cfg.get(dotted, default)
    cursor = cfg
    for part in dotted.split("."):
        if isinstance(cursor, Mapping) and part in cursor:
            cursor = cursor[part]
        else:
            return default
    return cursor


def evaluate_agreement(
    hmm_payload: Optional[Mapping[str, Any]] = None,
    hsmm_reading: Optional[Mapping[str, Any]] = None,
    trend_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Combine the three components into one conservative direction verdict.

    ``all_agree`` is true only when all three components are available, map to one
    of BULL/BEAR/SIDEWAYS, and report the same direction.  A missing component,
    an unmapped regime key or a Trend ``NEUTRAL`` reading (which maps to SIDEWAYS)
    can therefore prevent an agreement, but can never manufacture one.
    """
    hmm = hmm_payload if isinstance(hmm_payload, Mapping) else {}
    hsmm = hsmm_reading if isinstance(hsmm_reading, Mapping) else {}
    trend = trend_state if isinstance(trend_state, Mapping) else {}

    def _usable(payload: Mapping[str, Any]) -> bool:
        # Components created by compute_signals always carry `available`.  Direct
        # unit-test payloads need not, so a missing flag means "assume available".
        return bool(payload.get("available", True))

    hmm_key = hmm.get("regime_key") or hmm.get("current_regime_key")
    hsmm_key = (
        hsmm.get("current_regime_key")
        or hsmm.get("current_regime")
        or hsmm.get("regime_key")
    )
    trend_raw = (
        trend.get("trend_direction")
        or trend.get("direction")
        or trend.get("current_direction")
    )

    directions = {
        "hmm": direction_from_regime_key(hmm_key) if _usable(hmm) else None,
        "hsmm": direction_from_regime_key(hsmm_key) if _usable(hsmm) else None,
        "trend": normalize_trend_direction(trend_raw) if _usable(trend) else None,
    }
    available = {name: value is not None for name, value in directions.items()}
    valid = [value for value in directions.values() if value is not None]
    all_agree = len(valid) == 3 and len(set(valid)) == 1 and valid[0] in DIRECTIONS
    direction = valid[0] if all_agree else None

    missing = [name for name, ok in available.items() if not ok]
    if missing:
        reason = "No usable direction from: " + ", ".join(missing)
    elif all_agree:
        reason = f"All three components report {direction}."
    else:
        detail = ", ".join(f"{name}={value}" for name, value in directions.items())
        reason = f"Directions differ ({detail})."

    readings = {
        "hmm": {
            "regime_key": hmm.get("regime_key"),
            "label": hmm.get("regime"),
            "confidence": _as_float(hmm.get("regime_probability")),
        },
        "hsmm": {
            "regime_key": hsmm_key,
            "bars_used": hsmm.get("bars_used"),
        },
        "trend": {
            "raw_direction": trend_raw,
            "label": trend.get("trend_label"),
            "score": _as_float(trend.get("trend_score")),
        },
    }

    return {
        "all_agree": all_agree,
        "agreement": all_agree,
        "status": "AGREE" if all_agree else "NO AGREE",
        "direction": direction,
        "directions": directions,
        "available": available,
        "reason": reason,
        "readings": readings,
    }


def _hsmm_reading(
    detector: RegimeDetector,
    window: pd.DataFrame,
    cfg: Config,
    *,
    errors: list,
) -> Dict[str, Any]:
    """Fit the lightweight duration model on a causal HMM regime prefix."""
    try:
        regimes_df = detector.detect(window)
    except Exception as exc:
        errors.append(f"HSMM regime series failed: {type(exc).__name__}: {exc}")
        return {"available": False, "reason": "HMM regime series failed"}

    if regimes_df is None or regimes_df.empty or "regime_key" not in regimes_df.columns:
        errors.append("HSMM regime series is empty or missing regime_key.")
        return {"available": False, "reason": "HMM regime series unavailable"}

    keys = [str(value).strip().upper() for value in regimes_df["regime_key"].tolist()]
    if len(keys) < 600:
        errors.append(
            f"Only {len(keys)} regime bars available; 600 are needed for the HSMM fit."
        )
        return {"available": False, "reason": "Not enough regime history"}

    states = tuple(dict.fromkeys(keys + list(_BASE_HSMM_STATES)))
    horizons_raw = _cfg_get(cfg, "hsmm.horizons", list(_DEFAULT_HORIZONS))
    horizons = []
    for raw in horizons_raw or _DEFAULT_HORIZONS:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value > 0 and value not in horizons:
            horizons.append(value)
    horizons = horizons or list(_DEFAULT_HORIZONS)

    hsmm_cfg = HSMMConfig(
        duration_distribution=str(
            _cfg_get(cfg, "hsmm.duration_distribution", "negative_binomial")
        ),
        max_duration_bars=int(_cfg_get(cfg, "hsmm.max_duration_bars", 288)),
        min_duration_bars=int(_cfg_get(cfg, "hsmm.min_duration_bars", 1)),
        states=states,
    )
    try:
        hsmm = HSMM(config=hsmm_cfg).fit(keys)
        idx = len(keys) - 1
        persistence = hsmm.predict_persistence(keys, idx=idx, horizons=horizons)
        remaining = hsmm.predict_remaining_duration(keys, idx=idx)
        next_probs = hsmm.predict_next_regime(keys, idx=idx)
    except Exception as exc:
        errors.append(f"HSMM fit failed: {type(exc).__name__}: {exc}")
        return {"available": False, "reason": "HSMM fit failed"}

    current_key = str(persistence.get("current_regime") or keys[idx])
    return {
        "available": True,
        "current_regime_key": current_key,
        "current_regime": current_key,
        "direction": direction_from_regime_key(current_key),
        "timestamp": str(regimes_df.index[-1]),
        "bars_used": len(keys),
        "age_bars": persistence.get("current_regime_age_bars"),
        "persistence": persistence,
        "remaining_duration": remaining,
        "next_probabilities": next_probs,
    }


def compute_signals(
    ohlcv: pd.DataFrame,
    cfg: Any,
    model_path: str,
    *,
    hsmm_bars: int = DEFAULT_HSMM_BARS,
) -> Dict[str, Any]:
    """Compute the HMM / HSMM / Trend agreement on a trailing futures window.

    Missing or failing components are reported as ``available=False``; the function
    never raises because one subsystem is unavailable.  The Trend ledger snapshot
    is included when present, but the agreement always uses the ledger-free
    ``current_state`` reading.
    """
    config = cfg if isinstance(cfg, Config) else Config(dict(cfg or {}))
    errors: list = []
    bars = max(1, int(hsmm_bars or DEFAULT_HSMM_BARS))
    frame = ohlcv if ohlcv is not None else pd.DataFrame()
    window = frame.tail(bars).copy() if not frame.empty else frame
    timestamp = str(window.index[-1]) if not window.empty else None
    price = (
        _as_float(window["close"].iloc[-1])
        if not window.empty and "close" in window.columns
        else None
    )

    model_file = Path(str(model_path))
    if not model_file.is_absolute():
        model_file = PROJECT_ROOT / model_file

    hmm_payload: Dict[str, Any] = {
        "available": False,
        "reason": "No candles loaded",
    }
    hsmm_reading: Dict[str, Any] = {
        "available": False,
        "reason": "No candles loaded",
    }
    trend_state: Dict[str, Any] = {
        "available": False,
        "reason": "No candles loaded",
    }

    if not window.empty:
        detector = None
        try:
            detector = RegimeDetector.load(model_path=str(model_file))
        except Exception as exc:
            errors.append(f"HMM model load failed: {type(exc).__name__}: {exc}")
            hmm_payload = {"available": False, "reason": "HMM model unavailable"}
            hsmm_reading = {"available": False, "reason": "HMM model unavailable"}

        if detector is not None:
            try:
                hmm_payload = dict(detector.detect_current_regime(window))
                hmm_payload["available"] = True
            except Exception as exc:
                errors.append(f"HMM detection failed: {type(exc).__name__}: {exc}")
                hmm_payload = {"available": False, "reason": "HMM detection failed"}
            hsmm_reading = _hsmm_reading(detector, window, config, errors=errors)

        try:
            settings = settings_from_config(config)
            trend_state = dict(current_state(window, settings))
            trend_state["available"] = bool(trend_state.get("available"))
        except Exception as exc:
            errors.append(f"Trend current state failed: {type(exc).__name__}: {exc}")
            trend_state = {"available": False, "reason": "Trend computation failed"}

    trend_snapshot: Dict[str, Any] = {
        "available": False,
        "note": "No trend ledger snapshot checked.",
    }
    if not window.empty:
        try:
            # Imported lazily: reading the ledger is optional for this signal.
            from .trend_intelligence.api import TrendIntelligenceAPI

            horizon = _cfg_get(config, "trend_intelligence.primary_horizon", "6h")
            trend_snapshot = TrendIntelligenceAPI(cfg=config).snapshot(
                horizon=horizon,
                as_of=window.index[-1],
                last_candle_timestamp=window.index[-1],
            )
        except Exception as exc:
            trend_snapshot = {
                "available": False,
                "note": f"Trend ledger snapshot unavailable: {type(exc).__name__}: {exc}",
            }

    agreement = evaluate_agreement(hmm_payload, hsmm_reading, trend_state)
    payload = {
        "as_of": timestamp,
        "timestamp": timestamp,
        "price": price,
        "agreement": agreement,
        "hmm": hmm_payload,
        "hsmm": hsmm_reading,
        "trend": trend_state,
        "trend_snapshot": trend_snapshot,
        "provenance": {
            "market": "futures",
            "symbol": "BTCUSDT",
            "interval": "15m",
            "model_path": str(model_file),
            "bars_available": int(len(frame)),
            "bars_used": int(len(window)),
        },
        "errors": errors,
    }
    return _jsonish(payload)
