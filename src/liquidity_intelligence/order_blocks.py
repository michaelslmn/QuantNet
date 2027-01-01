"""Candle-based (Pine-style) order blocks.

Ported from the common "Order Blocks" Pine Script idea: an order block is the
last opposite-coloured candle before a break of market structure.  A bearish
break of structure (close below the prior N-bar low) creates a supply block from
the last bullish candle; a bullish break of structure (close above the prior
N-bar high) creates a demand block from the last bearish candle.

Zones stay active until price closes beyond their far edge, and are flagged as
mitigated once price trades back into them.  Unlike order-book walls, these
levels are derived solely from OHLCV candles and persist across snapshots as
long as the structure remains valid.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

DEFAULT_ORDER_BLOCK_OPTIONS: Dict[str, Any] = {
    "enabled": True,
    "candle_range": 25,
    "max_bars_back": 5000,
    "max_origin_age_bars": 1000,
    "max_distance_pct": 5.0,
    "top_n": 5,
}


def order_block_options(raw: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Resolve candle-order-block options from config or a raw section mapping.

    Accepts the full config (``{"liquidity_intelligence": {"order_blocks": ...}}``),
    the ``liquidity_intelligence`` section, or the ``order_blocks`` section itself.
    """
    opts = dict(DEFAULT_ORDER_BLOCK_OPTIONS)
    source: Optional[Mapping[str, Any]] = raw
    if isinstance(source, Mapping):
        nested = source.get("liquidity_intelligence")
        if isinstance(nested, Mapping):
            source = nested
        section = source.get("order_blocks")
        if isinstance(section, Mapping):
            source = section
        for key, value in source.items():
            if key in DEFAULT_ORDER_BLOCK_OPTIONS and value is not None:
                opts[str(key)] = value
    return opts


def _as_int(value: Any, default: int, *, minimum: int = 1) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(minimum, number)


def _as_float(value: Any, default: float, *, minimum: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return number if number == number and number >= minimum else default


def _prepare_frame(ohlcv: pd.DataFrame, max_bars_back: int):
    if ohlcv is None or len(ohlcv) == 0:
        return None
    frame = ohlcv.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        if "timestamp" in frame.columns:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
            frame = frame.dropna(subset=["timestamp"]).set_index("timestamp")
        else:
            frame.index = pd.RangeIndex(len(frame))
    else:
        frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    required = ("open", "high", "low", "close")
    if any(col not in frame.columns for col in required):
        return None
    for col in required:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=list(required))
    if len(frame) > max_bars_back:
        frame = frame.iloc[-max_bars_back:]
    return frame


def _time_text(index: Any, position: int) -> Optional[str]:
    try:
        value = index[position]
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        return str(value)
    except Exception:
        return None


def candle_order_blocks(
    ohlcv: pd.DataFrame,
    options: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute active supply/demand order blocks from OHLCV candles.

    Parameters
    ----------
    ohlcv:
        OHLCV frame indexed by UTC timestamp (or containing a ``timestamp`` column).
    options:
        Optional order-block options mapping (see ``DEFAULT_ORDER_BLOCK_OPTIONS``).

    Returns
    -------
    dict with ``supply`` and ``demand`` lists of active zones, sorted nearest-first.
    """
    opts = order_block_options(options)
    if not bool(opts.get("enabled", True)):
        return {"supply": [], "demand": [], "options": opts, "available": False}
    candle_range = _as_int(opts.get("candle_range"), 25, minimum=2)
    max_bars_back = _as_int(opts.get("max_bars_back"), 5000, minimum=candle_range + 2)
    max_origin_age = _as_int(opts.get("max_origin_age_bars"), 1000, minimum=1)
    max_distance_pct = _as_float(opts.get("max_distance_pct"), 5.0, minimum=0.0)
    top_n = _as_int(opts.get("top_n"), 5, minimum=1)

    frame = _prepare_frame(ohlcv, max_bars_back)
    if frame is None or len(frame) < candle_range + 2:
        return {"supply": [], "demand": [], "options": opts, "available": False}

    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    n = len(frame)

    prior_low = (
        pd.Series(lows)
        .rolling(candle_range, min_periods=candle_range)
        .min()
        .shift(1)
        .to_numpy(dtype=float)
    )
    prior_high = (
        pd.Series(highs)
        .rolling(candle_range, min_periods=candle_range)
        .max()
        .shift(1)
        .to_numpy(dtype=float)
    )

    supply_zones: List[Dict[str, Any]] = []
    demand_zones: List[Dict[str, Any]] = []
    last_up: Optional[Dict[str, Any]] = None
    last_down: Optional[Dict[str, Any]] = None
    last_high_since_up: Optional[float] = None
    last_low_since_down: Optional[float] = None
    last_demand_created_index = -1

    for i in range(n):
        open_i = opens[i]
        high_i = highs[i]
        low_i = lows[i]
        close_i = closes[i]

        bearish_break = (
            i > 0
            and prior_low[i] == prior_low[i]
            and prior_low[i - 1] == prior_low[i - 1]
            and close_i < prior_low[i]
            and closes[i - 1] >= prior_low[i - 1]
        )
        if (
            bearish_break
            and last_up is not None
            and i - int(last_up["index"]) < max_origin_age
        ):
            top = last_high_since_up if last_high_since_up is not None else last_up["high"]
            bottom = float(last_up["low"])
            if top > bottom:
                supply_zones.append(
                    {
                        "side": "ask",
                        "source": "candle_ob",
                        "low": float(bottom),
                        "high": float(top),
                        "origin_index": int(last_up["index"]),
                        "origin_time": last_up["time"],
                        "formed_index": int(i),
                        "formed_at": _time_text(frame.index, i),
                        "mitigated": False,
                        "state": "active",
                    }
                )

        bullish_break = (
            i > 0
            and prior_high[i] == prior_high[i]
            and prior_high[i - 1] == prior_high[i - 1]
            and close_i > prior_high[i]
            and closes[i - 1] <= prior_high[i - 1]
        )
        if (
            bullish_break
            and last_down is not None
            and i - int(last_down["index"]) < max_origin_age
            and i > last_demand_created_index
        ):
            top = float(last_down["high"])
            bottom = (
                last_low_since_down if last_low_since_down is not None else last_down["low"]
            )
            if top > bottom:
                demand_zones.append(
                    {
                        "side": "bid",
                        "source": "candle_ob",
                        "low": float(bottom),
                        "high": float(top),
                        "origin_index": int(last_down["index"]),
                        "origin_time": last_down["time"],
                        "formed_index": int(i),
                        "formed_at": _time_text(frame.index, i),
                        "mitigated": False,
                        "state": "active",
                    }
                )
                last_demand_created_index = i

        # Supply block is invalidated by a close above its high; otherwise flag
        # it mitigated when the bar trades back into the zone.
        kept_supply: List[Dict[str, Any]] = []
        for zone in supply_zones:
            if close_i > zone["high"]:
                continue
            if not zone["mitigated"] and high_i >= zone["low"] and low_i <= zone["high"]:
                zone["mitigated"] = True
            kept_supply.append(zone)
        supply_zones = kept_supply

        # Demand block is invalidated by a close below its low.
        kept_demand: List[Dict[str, Any]] = []
        for zone in demand_zones:
            if close_i < zone["low"]:
                continue
            if not zone["mitigated"] and high_i >= zone["low"] and low_i <= zone["high"]:
                zone["mitigated"] = True
            kept_demand.append(zone)
        demand_zones = kept_demand

        # Record the latest opposite candles after break checks, mirroring the
        # Pine script's execution order (break checks use prior-bar state).
        if close_i < open_i:
            last_down = {
                "index": i,
                "time": _time_text(frame.index, i),
                "high": float(high_i),
                "low": float(low_i),
            }
            last_low_since_down = float(low_i)
        if close_i > open_i:
            last_up = {
                "index": i,
                "time": _time_text(frame.index, i),
                "high": float(high_i),
                "low": float(low_i),
            }
            last_high_since_up = float(high_i)
        if last_high_since_up is not None:
            last_high_since_up = max(float(last_high_since_up), float(high_i))
        if last_low_since_down is not None:
            last_low_since_down = min(float(last_low_since_down), float(low_i))

    last_close = float(closes[-1])

    def _finalize(zones: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for zone in zones:
            low = float(zone["low"])
            high = float(zone["high"])
            if low <= 0 or high <= low:
                continue
            if zone.get("side") == "ask":
                nearest_edge = low
            else:
                nearest_edge = high
            distance_pct = abs(nearest_edge - last_close) / last_close * 100.0
            if max_distance_pct > 0 and distance_pct > max_distance_pct:
                continue
            out.append(
                {
                    **zone,
                    "center": (low + high) / 2.0,
                    "notional_usdt": None,
                    "qty": None,
                    "levels": 1,
                    "width_pct": (high - low) / last_close * 100.0,
                    "distance_pct": distance_pct,
                    "candle_range": candle_range,
                }
            )
        out.sort(key=lambda row: row["distance_pct"])
        return out[:top_n]

    return {
        "supply": _finalize(supply_zones),
        "demand": _finalize(demand_zones),
        "options": opts,
        "available": True,
        "last_close": last_close,
        "candle_range": candle_range,
    }
