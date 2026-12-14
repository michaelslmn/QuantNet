"""Objective, event-based reversal labels.

A normal pullback is not a reversal.  An event is accepted only when a causal
market-structure break (BOS/CHoCH) against the current trend clears an ATR noise
band and is accompanied by displacement.  Nearby breaks are clustered into a
single event so overlapping horizons cannot manufacture duplicate outcomes.

For each origin and forward horizon the target is the *first* accepted event in
``(origin, origin + h]``.  If none occurs the outcome is ``continuation``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..features import atr, ema
from .config import (
    DIRECTION_TRANSITIONS,
    OUTCOME_CLASSES,
    TREND_CLASSES,
    TrendReversalSettings,
)
from .indicators import confirmed_swings, structure_events, trend_direction

_NAN = float("nan")


@dataclass(frozen=True)
class ReversalEvent:
    event_id: str
    index: int
    timestamp: pd.Timestamp
    direction: str  # Bullish / Bearish
    from_trend: str  # Bullish / Bearish / Sideways
    kind: str  # CHoCH / BOS
    confirmation_index: int
    confirmation_timestamp: pd.Timestamp
    displacement_atr: float


def outcome_classes(trend: str) -> Tuple[str, ...]:
    """Mutually exclusive outcomes for a given origin trend."""
    name = str(trend)
    if name not in DIRECTION_TRANSITIONS:
        raise ValueError(f"unknown trend {trend!r}; expected one of {list(TREND_CLASSES)}")
    return DIRECTION_TRANSITIONS[name]


def _event_id(timestamp: Any, index: int, direction: str, kind: str) -> str:
    stamp = pd.Timestamp(timestamp)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    payload = f"{stamp.isoformat()}|{index}|{direction}|{kind}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def label_documentation() -> pd.DataFrame:
    rows = [
        ("Structure", "BOS/CHoCH at causally confirmed swing pivots", "right-bars confirmation; no future candles"),
        ("Noise band", "break must exceed level by labels.noise_atr x ATR", "excludes ordinary pullbacks"),
        ("Displacement", "bar move must exceed labels.displacement_atr x ATR", "excludes slow drift"),
        ("Direction", "event must oppose the origin trend; Sideways may break either way", "Bullish->Bearish, Bearish->Bullish, sideways breakouts"),
        ("Dedup", "events within labels.cluster_bars collapse to the first", "prevents overlapping-horizon duplicates"),
        ("Target", "first event in (origin, origin + h]; otherwise continuation", "outcomes within a trend are mutually exclusive"),
    ]
    return pd.DataFrame(rows, columns=["rule", "definition", "reason"])


def detect_reversal_events(
    ohlcv: pd.DataFrame,
    settings: TrendReversalSettings,
    *,
    trend_states: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Return accepted reversal events as a DataFrame (empty if none)."""
    required = {"high", "low", "close"}
    missing = required.difference(ohlcv.columns)
    if missing:
        raise ValueError(f"ohlcv is missing columns: {sorted(missing)}")
    close = ohlcv["close"].astype(float)
    high = ohlcv["high"].astype(float)
    low = ohlcv["low"].astype(float)
    index = ohlcv.index
    n = len(index)
    cfg_l = settings.labels
    cfg_f = settings.features

    atr_series = atr(high, low, close, int(cfg_f["atr_period"]))
    if trend_states is None:
        direction = trend_direction(
            high,
            low,
            close,
            atr_series,
            ema_fast=int(cfg_f["ema_fast"]),
            ema_slow=int(cfg_f["ema_slow"]),
            adx_period=int(cfg_f["adx_period"]),
            adx_threshold=float(settings.trend["adx_threshold"]),
            sideways_atr_band=float(settings.trend["sideways_atr_band"]),
        ).to_numpy()
        states = pd.Series(
            np.where(direction > 0, "Bullish", np.where(direction < 0, "Bearish", "Sideways")),
            index=index,
        )
    else:
        states = pd.Series([str(v) for v in trend_states], index=index)
    codes = states.map({"Bullish": 1, "Bearish": -1, "Sideways": 0}).fillna(0).to_numpy()

    swing_h, swing_l, level_h, level_l = confirmed_swings(
        high,
        low,
        atr_series,
        int(cfg_l["swing_left"]),
        int(cfg_l["swing_right"]),
        float(cfg_l["min_swing_atr"]),
    )
    structure = structure_events(
        close,
        atr_series,
        swing_h,
        swing_l,
        level_h,
        level_l,
        noise_atr=float(cfg_l["noise_atr"]),
        min_displacement_atr=0.0,
        direction=codes,
    )

    displacement_threshold = float(cfg_l["displacement_atr"])
    cluster = int(cfg_l["cluster_bars"])
    records: List[ReversalEvent] = []
    last_accepted = -10**9

    fast = ema(close, int(cfg_f["ema_fast"])).to_numpy()
    slow = ema(close, int(cfg_f["ema_slow"])).to_numpy()
    c = close.to_numpy()
    a = atr_series.to_numpy()
    choch_up = structure["choch_up"].to_numpy(dtype=bool)
    choch_down = structure["choch_down"].to_numpy(dtype=bool)
    bos_up = structure["bos_up"].to_numpy(dtype=bool)
    bos_down = structure["bos_down"].to_numpy(dtype=bool)

    for t in range(1, n):
        if not np.isfinite(a[t]) or a[t] <= 0:
            continue
        move = abs(c[t] - c[t - 1]) / a[t]
        if move < displacement_threshold:
            continue
        from_trend = states.iloc[t]
        candidates: List[Tuple[str, str]] = []
        if choch_down[t]:
            candidates.append(("Bearish", "CHoCH"))
        if choch_up[t]:
            candidates.append(("Bullish", "CHoCH"))
        if not cfg_l["require_structure"]:
            if bos_down[t] and from_trend != "Bearish":
                candidates.append(("Bearish", "BOS"))
            if bos_up[t] and from_trend != "Bullish":
                candidates.append(("Bullish", "BOS"))
            cross_up = np.isfinite(fast[t]) and np.isfinite(slow[t]) and fast[t] > slow[t] and fast[t - 1] <= slow[t - 1]
            cross_down = np.isfinite(fast[t]) and np.isfinite(slow[t]) and fast[t] < slow[t] and fast[t - 1] >= slow[t - 1]
            if cross_down and from_trend != "Bearish":
                candidates.append(("Bearish", "EMA"))
            if cross_up and from_trend != "Bullish":
                candidates.append(("Bullish", "EMA"))
        if not candidates:
            continue
        if str(from_trend) == "Sideways":
            accepted = candidates
        else:
            accepted = [item for item in candidates if item[0] != str(from_trend)]
        if not accepted:
            continue
        direction, kind = accepted[0]
        if t - last_accepted < cluster:
            continue
        stamp = pd.Timestamp(index[t])
        records.append(
            ReversalEvent(
                event_id=_event_id(stamp, t, direction, kind),
                index=int(t),
                timestamp=stamp,
                direction=direction,
                from_trend=str(from_trend),
                kind=kind,
                confirmation_index=int(t),
                confirmation_timestamp=stamp,
                displacement_atr=float(move),
            )
        )
        last_accepted = t

    columns = [
        "event_id",
        "index",
        "timestamp",
        "direction",
        "from_trend",
        "kind",
        "confirmation_index",
        "confirmation_timestamp",
        "displacement_atr",
    ]
    if not records:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in columns})
    return pd.DataFrame([r.__dict__ for r in records], columns=columns).sort_values("index").reset_index(drop=True)


def build_targets(
    events: pd.DataFrame,
    origin_indices: Sequence[int],
    ohlcv_index: pd.Index,
    trend_states: pd.Series,
    settings: TrendReversalSettings,
) -> pd.DataFrame:
    """Assign one target row per origin x horizon."""
    if len(origin_indices) == 0:
        return pd.DataFrame()
    stamps = pd.to_datetime(ohlcv_index, utc=True)
    states = pd.Series([str(v) for v in trend_states], index=range(len(ohlcv_index)))
    n = len(ohlcv_index)

    if events is None or events.empty:
        by_direction: Dict[str, np.ndarray] = {"Bullish": np.array([], dtype=int), "Bearish": np.array([], dtype=int)}
        event_ids: Dict[int, Tuple[str, pd.Timestamp]] = {}
    else:
        by_direction = {
            "Bullish": events.loc[events["direction"] == "Bullish", "index"].astype(int).to_numpy(),
            "Bearish": events.loc[events["direction"] == "Bearish", "index"].astype(int).to_numpy(),
        }
        event_ids = {
            int(row["index"]): (str(row["event_id"]), pd.Timestamp(row["confirmation_timestamp"]))
            for _, row in events.iterrows()
        }

    rows: List[Dict[str, Any]] = []
    for origin in [int(i) for i in origin_indices]:
        trend = states.iloc[origin] if origin < len(states) else "Sideways"
        allowed = outcome_classes(trend)
        for horizon in settings.horizons:
            end = origin + horizon.bars
            matured = end < n
            best_index = -1
            best_direction = ""
            for direction in ("Bullish", "Bearish"):
                candidate = "to_bullish" if direction == "Bullish" else "to_bearish"
                if candidate not in allowed:
                    continue
                positions = by_direction[direction]
                future = positions[(positions > origin) & (positions <= end)]
                if future.size and (best_index < 0 or future.min() < best_index):
                    best_index = int(future.min())
                    best_direction = direction
            if best_index >= 0:
                outcome = "to_bullish" if best_direction == "Bullish" else "to_bearish"
                event_id, confirmation = event_ids[best_index]
                lag = best_index - origin
            else:
                outcome, event_id, confirmation, lag = "continuation", None, pd.NaT, np.nan
            rows.append(
                {
                    "origin_index": origin,
                    "timestamp": stamps[origin],
                    "trend": trend,
                    "horizon_label": horizon.label,
                    "horizon_bars": horizon.bars,
                    "outcome": outcome,
                    "target_direction": best_direction or None,
                    "event_id": event_id,
                    "outcome_index": best_index if best_index >= 0 else np.nan,
                    "confirmation_timestamp": confirmation,
                    "confirmation_lag_bars": lag,
                    "y_reversal": int(outcome != "continuation"),
                    "matured": bool(matured),
                }
            )
    return pd.DataFrame(rows)


def target_summary(targets: pd.DataFrame) -> pd.DataFrame:
    """Counts by trend / horizon / outcome, useful for honesty checks."""
    if targets is None or targets.empty:
        return pd.DataFrame(columns=["trend", "horizon_label", "outcome", "n", "share"])
    grouped = (
        targets.groupby(["trend", "horizon_label", "outcome"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    total = grouped.groupby(["trend", "horizon_label"])["n"].transform("sum")
    grouped["share"] = grouped["n"] / total
    return grouped.sort_values(["trend", "horizon_label", "outcome"]).reset_index(drop=True)


__all__ = [
    "ReversalEvent",
    "build_targets",
    "detect_reversal_events",
    "label_documentation",
    "outcome_classes",
    "target_summary",
]
