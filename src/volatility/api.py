"""Read-only structured volatility forecast API.

This module exposes ledger-backed forecasts for other QuantNet components.
It never refits models, never rewrites history, and never fabricates values.
Volatility outputs are risk/context inputs: they do not independently create
directional signals or increase leverage. Contraction is not breakout proof.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import VolatilitySettings, settings_from_config
from .ledger import load_evaluations, load_forecasts
from .reporting import forecasts_at_or_before, merge_forecasts_evaluations


@dataclass
class VolatilityHorizonSnapshot:
    horizon_label: str
    horizon_bars: int
    forecast_variance: Optional[float]
    forecast_volatility: Optional[float]
    forecast_volatility_annualized: Optional[float]
    p_up: Optional[float]
    p_down: Optional[float]
    p_flat: Optional[float]
    predicted_direction: Optional[str]
    vol_regime_class: Optional[str]
    p_spike: Optional[float]
    p_contraction: Optional[float]
    forecast_variance_low: Optional[float]
    forecast_variance_high: Optional[float]
    uncertainty_method: Optional[str]
    status: str
    reason: Optional[str] = None


@dataclass
class VolatilitySnapshot:
    as_of: Optional[str]
    symbol: str
    timeframe: str
    model_id: Optional[str]
    model_version: Optional[str]
    config_hash: Optional[str]
    is_stale: bool
    stale_reason: Optional[str]
    horizons: List[VolatilityHorizonSnapshot] = field(default_factory=list)
    notes: List[str] = field(default_factory=lambda: [
        "Volatility forecasts are risk/context outputs; they do not independently determine directional signals.",
        "Volatility forecasts must not automatically increase leverage.",
        "Contraction indicates lower expected variance, not breakout proof.",
    ])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sf(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except Exception:
        return None
    return x if pd.notna(x) else None


def latest_volatility_snapshot(
    settings: Optional[VolatilitySettings] = None,
    *,
    cfg=None,
    cutoff: Any = None,
    model_id: Optional[str] = None,
    target_kind: Optional[str] = None,
    joined: Optional[pd.DataFrame] = None,
) -> VolatilitySnapshot:
    if settings is None:
        settings = settings_from_config(cfg)
    if joined is None:
        forecasts = load_forecasts(settings.ledger_path())
        evals = load_evaluations(settings.evaluations_path())
        joined = merge_forecasts_evaluations(forecasts, evals)
    if cutoff is not None:
        joined = forecasts_at_or_before(joined, cutoff)
    if joined is None or joined.empty:
        return VolatilitySnapshot(
            as_of=None, symbol=settings.symbol, timeframe=settings.timeframe,
            model_id=model_id, model_version=None, config_hash=None,
            is_stale=True, stale_reason="no volatility forecast rows available",
        )
    frame = joined.copy()
    if model_id:
        frame = frame[frame["model_id"] == str(model_id)]
    if target_kind and "target_kind" in frame.columns:
        frame = frame[frame["target_kind"].astype(str) == str(target_kind)]
    if frame.empty:
        return VolatilitySnapshot(
            as_of=None, symbol=settings.symbol, timeframe=settings.timeframe,
            model_id=model_id, model_version=None, config_hash=None,
            is_stale=True, stale_reason=f"no rows for model_id={model_id!r}",
        )
    frame["origin_timestamp"] = pd.to_datetime(frame["origin_timestamp"], utc=True, errors="coerce")
    latest_origin = frame["origin_timestamp"].max()
    latest = frame[frame["origin_timestamp"] == latest_origin].copy()
    if model_id is None and "model_id" in latest.columns:
        # Prefer historical/baseline for stable API default when unspecified.
        preferred = ["historical", "rolling_std", "har_rv", "garch"]
        chosen = next((m for m in preferred if m in set(latest["model_id"])), str(latest["model_id"].iloc[0]))
        latest = latest[latest["model_id"] == chosen]
    row0 = latest.iloc[0]
    horizons: List[VolatilityHorizonSnapshot] = []
    for _, r in latest.sort_values("horizon_bars").iterrows():
        reason = None
        status = str(r.get("status") or "unknown")
        if status != "ok":
            reason = str(r.get("message") or "forecast unavailable")
        horizons.append(VolatilityHorizonSnapshot(
            horizon_label=str(r.get("horizon_label")),
            horizon_bars=int(r.get("horizon_bars")) if pd.notna(r.get("horizon_bars")) else -1,
            forecast_variance=_sf(r.get("forecast_variance")),
            forecast_volatility=_sf(r.get("forecast_volatility")),
            forecast_volatility_annualized=_sf(r.get("forecast_volatility_annualized")),
            p_up=_sf(r.get("p_up")),
            p_down=_sf(r.get("p_down")),
            p_flat=_sf(r.get("p_flat")),
            predicted_direction=str(r.get("predicted_direction")) if pd.notna(r.get("predicted_direction")) else None,
            vol_regime_class=str(r.get("vol_regime_class")) if pd.notna(r.get("vol_regime_class")) else None,
            p_spike=_sf(r.get("p_spike")),
            p_contraction=_sf(r.get("p_contraction")),
            forecast_variance_low=_sf(r.get("forecast_variance_low")),
            forecast_variance_high=_sf(r.get("forecast_variance_high")),
            uncertainty_method=str(r.get("uncertainty_method")) if pd.notna(r.get("uncertainty_method")) else None,
            status=status,
            reason=reason,
        ))
    stale = False
    stale_reason = None
    if cutoff is not None and pd.notna(latest_origin):
        cutoff_ts = pd.Timestamp(cutoff)
        cutoff_ts = cutoff_ts.tz_localize("UTC") if cutoff_ts.tzinfo is None else cutoff_ts.tz_convert("UTC")
        age = cutoff_ts - pd.Timestamp(latest_origin)
        if age > pd.Timedelta(minutes=int(settings.bar_minutes) * 2):
            stale = True
            stale_reason = f"latest volatility origin is {age} before cutoff"
    return VolatilitySnapshot(
        as_of=pd.Timestamp(latest_origin).isoformat() if pd.notna(latest_origin) else None,
        symbol=settings.symbol,
        timeframe=settings.timeframe,
        model_id=str(row0.get("model_id")) if pd.notna(row0.get("model_id")) else None,
        model_version=str(row0.get("model_version")) if pd.notna(row0.get("model_version")) else None,
        config_hash=str(row0.get("config_hash")) if pd.notna(row0.get("config_hash")) else None,
        is_stale=stale,
        stale_reason=stale_reason,
        horizons=horizons,
    )
