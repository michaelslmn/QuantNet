"""Read-only views over the forecast ledger.

The UI must never rebuild a historical forecast from current parameters: a
forecast row records what the process knew at its origin (config hash, model
version, training window, regime probabilities), and the ledger is the only
supported source for it.  Everything in this module is therefore a pure query
over rows written by :mod:`src.volatility.walk_forward`.

Two conventions matter for the charts
-------------------------------------
1. A forecast is an *expectation over the next h bars*, not an observation at
   its origin.  Charts plot it at the origin as a marker and, where the outcome
   has matured, draw the realised value at the **maturity** timestamp.  A
   continuous "forecast line" through time is never drawn as if it were
   realised data.
2. Only rows with ``origin_timestamp <= cutoff`` are returned by
   :func:`forecasts_at_or_before`, so the Timeline page cannot accidentally show
   a forecast generated after the bar the user is asking about.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import VolatilitySettings
from .ledger import load_evaluations, load_forecasts


def _to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def merge_forecasts_evaluations(
    forecasts: pd.DataFrame, evaluations: pd.DataFrame
) -> pd.DataFrame:
    """Join every forecast to its matured outcome (left join; immature rows stay)."""
    if forecasts is None or forecasts.empty:
        return pd.DataFrame()
    frame = forecasts.copy()
    frame["origin_timestamp"] = _to_utc(frame["origin_timestamp"])
    frame["horizon_bars"] = pd.to_numeric(frame["horizon_bars"], errors="coerce").astype("Int64")
    for column in ("forecast_variance", "forecast_volatility", "per_bar_variance"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if evaluations is None or evaluations.empty:
        for column in (
            "realized_variance",
            "realized_volatility",
            "realized_volatility_annualized",
            "qlike_loss",
            "outcome_end",
            "outcome_status",
        ):
            frame[column] = np.nan
        return frame
    evals = evaluations.copy()
    # Carry every evaluation column (including v2 additive realised targets) so
    # metric_table and UI diagnostics can score auxiliary targets.  Keep all
    # columns that exist in the evaluations table.
    keep = [c for c in evals.columns if c != "experiment_id"]
    evals = evals.loc[:, keep].drop_duplicates(subset=["forecast_id"], keep="first")
    merged = frame.merge(evals, on="forecast_id", how="left")
    for column in ("outcome_start", "outcome_end"):
        if column in merged:
            merged[column] = _to_utc(merged[column])
    return merged


def load_bundle(settings: VolatilitySettings) -> Dict[str, pd.DataFrame]:
    """Load both ledger tables and the joined view the UI works with."""
    forecasts = load_forecasts(settings.ledger_path())
    evaluations = load_evaluations(settings.evaluations_path())
    joined = merge_forecasts_evaluations(forecasts, evaluations)
    return {"forecasts": forecasts, "evaluations": evaluations, "joined": joined}


def ledger_status(settings: VolatilitySettings) -> Dict[str, Any]:
    """Cheap metadata for the page header, without loading every row twice."""
    path = settings.ledger_path()
    eval_path = settings.evaluations_path()
    return {
        "ledger_path": str(path),
        "ledger_exists": path.exists(),
        "ledger_bytes": int(path.stat().st_size) if path.exists() else 0,
        "evaluations_path": str(eval_path),
        "evaluations_exists": eval_path.exists(),
        "evaluations_bytes": int(eval_path.stat().st_size) if eval_path.exists() else 0,
    }


def forecasts_at_or_before(joined: pd.DataFrame, cutoff: Any) -> pd.DataFrame:
    """Rows whose origin is at or before ``cutoff`` (strictly causal selection)."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    cutoff_ts = pd.Timestamp(cutoff)
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    else:
        cutoff_ts = cutoff_ts.tz_convert("UTC")
    return joined.loc[joined["origin_timestamp"] <= cutoff_ts].copy()


def latest_origin(
    joined: pd.DataFrame, *, before: Any = None, model_id: Optional[str] = None
) -> Optional[pd.Timestamp]:
    frame = joined
    if model_id:
        frame = frame.loc[frame["model_id"] == model_id]
    if before is not None:
        frame = forecasts_at_or_before(frame, before)
    if frame is None or frame.empty:
        return None
    return pd.Timestamp(frame["origin_timestamp"].max())


def row_at_origin(
    joined: pd.DataFrame,
    origin: Any,
    *,
    horizon_label: str,
    model_id: str,
) -> Optional[pd.Series]:
    """The single ledger row for one origin/model/horizon, if it exists."""
    origin_ts = pd.Timestamp(origin)
    mask = (
        (joined["origin_timestamp"] == origin_ts)
        & (joined["horizon_label"] == str(horizon_label))
        & (joined["model_id"] == str(model_id))
    )
    rows = joined.loc[mask]
    if rows.empty:
        return None
    return rows.iloc[-1]


def current_overview(joined: pd.DataFrame, horizon_label: str) -> pd.DataFrame:
    """Latest forecast per model at its own most recent origin."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    frame = joined.loc[joined["horizon_label"] == str(horizon_label)]
    if frame.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for model_id, group in frame.groupby("model_id", sort=False):
        latest = group["origin_timestamp"].max()
        row = group.loc[group["origin_timestamp"] == latest].iloc[-1]
        rows.append(
            {
                "model": row.get("model_label") or model_id,
                "model_id": model_id,
                "origin": latest,
                "horizon": str(horizon_label),
                "forecast_vol": _safe_float(row.get("forecast_volatility")),
                "forecast_vol_annualized": _annualized_horizon_vol(row),
                "per_bar_variance": _safe_float(row.get("per_bar_variance")),
                "status": row.get("status"),
                "outcome_status": row.get("outcome_status"),
                "realized_vol": _safe_float(row.get("realized_volatility")),
                "realized_vol_annualized": _safe_float(row.get("realized_volatility_annualized")),
                "qlike": _safe_float(row.get("qlike_loss")),
                "regime": row.get("regime_label"),
                "vol_regime_class": row.get("vol_regime_class"),
                "p_up": _safe_float(row.get("p_up")),
                "p_down": _safe_float(row.get("p_down")),
                "p_flat": _safe_float(row.get("p_flat")),
                "predicted_direction": row.get("predicted_direction"),
                "p_spike": _safe_float(row.get("p_spike")),
                "p_contraction": _safe_float(row.get("p_contraction")),
                "forecast_variance_low": _safe_float(row.get("forecast_variance_low")),
                "forecast_variance_high": _safe_float(row.get("forecast_variance_high")),
                "model_version": row.get("model_version"),
                "config_hash": row.get("config_hash"),
                "n_train": _safe_int(row.get("n_train")),
                "forecast_id": row.get("forecast_id"),
            }
        )
    return pd.DataFrame(rows)


def _safe_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _annualized_horizon_vol(row: pd.Series) -> Optional[float]:
    """Annualised volatility over the whole horizon: sqrt(RV_h / h * bars_per_year)."""
    variance = _safe_float(row.get("forecast_variance"))
    bars = _safe_float(row.get("horizon_bars"))
    annual = _safe_float(row.get("annualization_bars"))
    if variance is None or not bars or not annual or variance <= 0:
        return None
    return float(np.sqrt(variance / bars * annual))


def forecast_points(
    joined: pd.DataFrame,
    *,
    model_id: str,
    horizon_label: str,
    cutoff: Any = None,
    bar_minutes: Optional[int] = None,
) -> pd.DataFrame:
    """Forecast markers with explicit maturity timestamps (never treated as realised)."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    frame = joined.loc[
        (joined["model_id"] == model_id) & (joined["horizon_label"] == horizon_label)
    ].copy()
    if cutoff is not None:
        frame = forecasts_at_or_before(frame, cutoff)
    if frame.empty:
        return pd.DataFrame()
    frame["forecast_vol_annualized_h"] = frame.apply(_annualized_horizon_vol, axis=1)
    # Expected maturity: origin + h bars.  Using the observed outcome_end when the
    # claim has matured keeps the marker on the real bar grid.  For an immature row
    # there is no observed end yet, so derive it from the bar spacing (regular
    # spacing is validated before any run); it is labelled as expected, never as
    # realised.
    if bar_minutes:
        expected = frame["origin_timestamp"] + pd.to_timedelta(
            frame["horizon_bars"].astype(float) * float(bar_minutes), unit="m"
        )
    else:
        expected = pd.Series(pd.NaT, index=frame.index)
    frame["expected_maturity_timestamp"] = expected
    frame["maturity_timestamp"] = frame["outcome_end"].fillna(expected)
    frame["is_matured"] = frame["outcome_status"].eq("matured")
    return frame.sort_values("origin_timestamp").reset_index(drop=True)


def forecast_realized_pairs(
    joined: pd.DataFrame, *, model_id: str, horizon_label: str
) -> pd.DataFrame:
    """Matured forecast/realised pairs for a calibration-style scatter."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    frame = joined.loc[
        (joined["model_id"] == model_id)
        & (joined["horizon_label"] == horizon_label)
        & joined["realized_variance"].notna()
    ].copy()
    if frame.empty:
        return pd.DataFrame()
    frame["forecast_vol"] = np.sqrt(frame["forecast_variance"].clip(lower=0))
    frame["realized_vol"] = np.sqrt(frame["realized_variance"].clip(lower=0))
    frame["forecast_vol_annualized_h"] = frame.apply(_annualized_horizon_vol, axis=1)
    frame["realized_vol_annualized_h"] = np.sqrt(
        frame["realized_variance"].clip(lower=0)
        / frame["horizon_bars"].astype(float)
        * frame["annualization_bars"].astype(float)
    )
    return frame


def coverage_table(joined: pd.DataFrame) -> pd.DataFrame:
    """Per model/horizon: how many forecasts exist versus how many have matured."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for (model_id, horizon_label), group in joined.groupby(
        ["model_id", "horizon_label"], sort=False
    ):
        matured = group["outcome_status"].eq("matured")
        scored = group["qlike_loss"].notna()
        rows.append(
            {
                "model_id": model_id,
                "model": group["model_label"].iloc[0],
                "horizon": horizon_label,
                "horizon_bars": int(group["horizon_bars"].iloc[0]),
                "forecasts": int(len(group)),
                "matured": int(matured.sum()),
                "immature": int((~matured).sum()),
                "scored": int(scored.sum()),
                "first_origin": group["origin_timestamp"].min(),
                "last_origin": group["origin_timestamp"].max(),
            }
        )
    return pd.DataFrame(rows)


def horizon_catalog(settings: VolatilitySettings) -> Dict[str, int]:
    return {h.label: int(h.bars) for h in settings.horizons}


def realised_vol_frame(
    ohlcv: pd.DataFrame, settings: VolatilitySettings, window: Optional[int] = None
) -> pd.DataFrame:
    """Causal trailing volatility for the overlay, in annualised per-bar units.

    This is *realised* (backward-looking) volatility computed from the active
    candles, not a forecast.  It is safe to compute in the UI because no model
    parameter is involved; the forecast history itself always comes from the
    ledger.
    """
    from .targets import log_returns, trailing_variance

    window = int(window or settings.realized_vol_window)
    returns = log_returns(ohlcv["close"])
    variance = trailing_variance(returns, window)
    frame = pd.DataFrame(index=ohlcv.index)
    frame["realized_per_bar_variance"] = variance
    frame["realized_vol_annualized"] = np.sqrt(
        variance.clip(lower=0) * float(settings.annualization_bars)
    )
    frame["expansion_ratio"] = (
        trailing_variance(returns, int(settings.har_windows[0]))
        / trailing_variance(returns, int(max(settings.har_windows)))
    ).replace([np.inf, -np.inf], np.nan)
    return frame
