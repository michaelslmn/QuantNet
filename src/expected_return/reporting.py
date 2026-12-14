"""Read-only reporting helpers for the forecast ledger.

Every helper is causal at the ledger level:

* ``forecasts_at_or_before(cutoff)`` keeps rows whose **origin** is at or before
  the cutoff.  A forecast is knowable at its origin.
* ``outcomes_at_or_before(cutoff)`` keeps rows whose **outcome timestamp** is at
  or before the cutoff, so a partially matured horizon never leaks a future
  return into a historical view.

A bare integer or float cutoff is rejected: timestamps are required so that
``0`` cannot silently mean 1970 and shadow a real date.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import ExpectedReturnSettings
from .ledger import join_predictions_outcomes, read_outcomes, read_predictions

TIMESTAMP_COLUMNS = ("timestamp", "forecast_end", "origin_timestamp", "outcome_timestamp")


def resolve_cutoff(cutoff: Any) -> pd.Timestamp:
    """Validate a cutoff timestamp and normalise it to UTC."""
    if isinstance(cutoff, (int, float, np.integer, np.floating)) and not isinstance(
        cutoff, bool
    ):
        raise TypeError(
            "cutoff must be a timestamp string/Timestamp, not a bare number "
            f"({cutoff!r}); a numeric cutoff can silently mean 1970-01-01"
        )
    if cutoff is None:
        raise TypeError("cutoff must not be None")
    stamp = pd.Timestamp(cutoff)
    if stamp is pd.NaT:
        raise TypeError(f"cutoff {cutoff!r} is not a valid timestamp")
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _timestamp(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_datetime(frame[column], utc=True, errors="coerce")


def forecasts_at_or_before(
    predictions: pd.DataFrame, cutoff: Any, *, column: str = "timestamp"
) -> pd.DataFrame:
    """Rows whose forecast origin is at or before ``cutoff``."""
    if predictions is None or predictions.empty:
        return predictions.copy() if predictions is not None else pd.DataFrame()
    if column not in predictions.columns:
        raise KeyError(f"predictions has no column {column!r}")
    stamp = resolve_cutoff(cutoff)
    values = _timestamp(predictions, column)
    return predictions.loc[values.notna() & (values <= stamp)].copy()


def outcomes_at_or_before(outcomes: pd.DataFrame, cutoff: Any) -> pd.DataFrame:
    """Matured outcomes whose outcome timestamp is at or before ``cutoff``."""
    if outcomes is None or outcomes.empty:
        return outcomes.copy() if outcomes is not None else pd.DataFrame()
    stamp = resolve_cutoff(cutoff)
    values = _timestamp(outcomes, "outcome_timestamp")
    matured = (
        outcomes["matured"].fillna(False).astype(bool)
        if "matured" in outcomes.columns
        else pd.Series(True, index=outcomes.index)
    )
    return outcomes.loc[matured & values.notna() & (values <= stamp)].copy()


def causal_join(
    predictions: pd.DataFrame, outcomes: pd.DataFrame, cutoff: Any
) -> pd.DataFrame:
    """Join only forecasts and outcomes that are knowable at ``cutoff``."""
    stamp = resolve_cutoff(cutoff)
    known_forecasts = forecasts_at_or_before(predictions, stamp)
    known_outcomes = outcomes_at_or_before(outcomes, stamp)
    joined = join_predictions_outcomes(known_forecasts, known_outcomes)
    if not joined.empty and "forecast_end" in joined.columns:
        joined["forecast_end"] = pd.to_datetime(
            joined["forecast_end"], utc=True, errors="coerce"
        )
    return joined


def load_ledger(settings: ExpectedReturnSettings) -> Dict[str, pd.DataFrame]:
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    return {
        "predictions": predictions,
        "outcomes": outcomes,
        "joined": join_predictions_outcomes(predictions, outcomes),
    }


def latest_forecast(
    joined: pd.DataFrame,
    *,
    horizon_label: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[pd.Series]:
    """The most recent forecast row after optional filtering."""
    if joined is None or joined.empty:
        return None
    frame = joined
    if horizon_label is not None and "horizon_label" in frame.columns:
        frame = frame.loc[frame["horizon_label"] == horizon_label]
    if model is not None and "model" in frame.columns:
        frame = frame.loc[frame["model"] == model]
    if frame.empty:
        return None
    frame = frame.sort_values("timestamp")
    return frame.iloc[-1]


def forecast_panel(
    joined: pd.DataFrame,
    *,
    horizon_label: Optional[str] = None,
    models: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Latest forecast per model for one horizon."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    frame = joined
    if horizon_label is not None:
        frame = frame.loc[frame["horizon_label"] == horizon_label]
    if models is not None:
        frame = frame.loc[frame["model"].isin(list(models))]
    if frame.empty:
        return pd.DataFrame()
    latest = frame.sort_values("timestamp").groupby("model", as_index=False).tail(1)
    return latest.sort_values("model").reset_index(drop=True)


def model_comparison(
    joined: pd.DataFrame,
    settings: ExpectedReturnSettings,
    *,
    horizon_label: Optional[str] = None,
) -> pd.DataFrame:
    """Matured metrics per model with skill against the zero baseline."""
    from .evaluation import metric_table

    if joined is None or joined.empty:
        return pd.DataFrame()
    frame = joined.loc[joined["actual_log_return"].notna()].copy()
    if frame.empty:
        return pd.DataFrame()
    horizon = horizon_label or settings.primary_horizon
    frame = frame.loc[frame["horizon_label"] == horizon]
    if frame.empty:
        return pd.DataFrame()
    table = metric_table(frame, settings, group_by=("model",))
    if table.empty:
        return table
    # Attach the paired bootstrap verdict when enough rows exist.
    from .evaluation import paired_bootstrap

    paired = paired_bootstrap(frame, settings, baseline="zero")
    if not paired.empty:
        verdict = paired.set_index("model")[["mean_difference", "ci_low", "ci_high", "beats_baseline"]]
        table = table.merge(verdict, left_on="model", right_index=True, how="left")
    return table.sort_values("mae", na_position="last").reset_index(drop=True)


def horizon_comparison(
    joined: pd.DataFrame,
    settings: ExpectedReturnSettings,
    *,
    model: str = "zero",
) -> pd.DataFrame:
    """Metrics per horizon for one model."""
    from .evaluation import metric_table

    if joined is None or joined.empty:
        return pd.DataFrame()
    frame = joined.loc[joined["actual_log_return"].notna()]
    frame = frame.loc[frame["model"] == model]
    if frame.empty:
        return pd.DataFrame()
    table = metric_table(frame, settings, group_by=("horizon_label",))
    if table.empty:
        return table
    order = {label: index for index, label in enumerate(settings.horizon_bars)}
    table["_order"] = table["horizon_label"].map(order).fillna(99)
    return table.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)


def volatility_diagnostics(joined: pd.DataFrame) -> pd.DataFrame:
    """Interval coverage and width by horizon, per model."""
    if joined is None or joined.empty or "forecast_uncertainty" not in joined.columns:
        return pd.DataFrame()
    frame = joined.copy()
    frame["forecast_uncertainty"] = pd.to_numeric(
        frame["forecast_uncertainty"], errors="coerce"
    )
    rows: List[Dict[str, Any]] = []
    for keys, group in frame.groupby(["model", "horizon_label"], sort=True):
        model, horizon = keys
        matured = group.loc[group["actual_log_return"].notna()]
        sigma = group["forecast_uncertainty"].dropna()
        coverage = (
            float(matured["interval_hit"].dropna().mean())
            if "interval_hit" in matured.columns and matured["interval_hit"].notna().any()
            else float("nan")
        )
        rows.append(
            {
                "model": model,
                "horizon_label": horizon,
                "n": int(len(matured)),
                "mean_sigma": float(sigma.mean()) if not sigma.empty else float("nan"),
                "mean_sigma_pct": float(sigma.mean() * 100.0) if not sigma.empty else float("nan"),
                "interval_coverage": coverage,
                "sigma_method": (
                    group["sigma_method"].dropna().iloc[-1]
                    if "sigma_method" in group.columns and group["sigma_method"].notna().any()
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def recent_outcome_status(
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    limit: int = 20,
) -> pd.DataFrame:
    """The latest origins with matured / immature status per model and horizon."""
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    frame = predictions.copy()
    if outcomes is not None and not outcomes.empty:
        frame = frame.merge(
            outcomes[["prediction_id", "actual_log_return", "outcome_timestamp", "interval_hit"]],
            on="prediction_id",
            how="left",
        )
    else:
        frame["actual_log_return"] = np.nan
        frame["outcome_timestamp"] = pd.NaT
        frame["interval_hit"] = np.nan
    frame["matured"] = frame["actual_log_return"].notna()
    frame = frame.sort_values(["timestamp", "horizon_bars", "model"]).groupby(
        ["horizon_label", "model"], as_index=False
    ).tail(1)
    frame = frame.sort_values("timestamp", ascending=False).head(int(limit))
    columns = [
        c
        for c in (
            "timestamp",
            "horizon_label",
            "model",
            "predicted_log_return",
            "predicted_direction",
            "prob_up",
            "forecast_uncertainty",
            "actual_log_return",
            "outcome_timestamp",
            "matured",
            "interval_hit",
        )
        if c in frame.columns
    ]
    return frame.loc[:, columns].reset_index(drop=True)


def prediction_history(
    joined: pd.DataFrame,
    *,
    horizon_label: str,
    model: str,
    limit: int = 500,
) -> pd.DataFrame:
    """Matured history for one model/horizon, chronological."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    frame = joined.loc[
        (joined["horizon_label"] == horizon_label) & (joined["model"] == model)
    ].copy()
    frame = frame.sort_values("timestamp").tail(int(limit))
    columns = [
        c
        for c in (
            "timestamp",
            "forecast_end",
            "predicted_log_return",
            "predicted_simple_return",
            "actual_log_return",
            "actual_simple_return",
            "interval_low",
            "interval_high",
            "forecast_uncertainty",
            "prob_up",
            "predicted_direction",
            "matured",
        )
        if c in frame.columns
    ]
    return frame.loc[:, columns].reset_index(drop=True)


def coverage_table(joined: pd.DataFrame, settings: ExpectedReturnSettings) -> pd.DataFrame:
    """Nominal vs realised interval coverage per horizon (all models)."""
    table = volatility_diagnostics(joined)
    if table.empty:
        return table
    nominal = float(settings.volatility.get("interval_coverage", 0.8))
    table["nominal_coverage"] = nominal
    table["gap"] = table["interval_coverage"] - nominal
    return table


def readiness_summary(settings: ExpectedReturnSettings) -> Dict[str, Any]:
    """Ledger presence and size, for page status panels."""
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    mature = int(outcomes["matured"].fillna(False).astype(bool).sum()) if not outcomes.empty else 0
    return {
        "predictions": int(len(predictions)),
        "outcomes": int(len(outcomes)),
        "matured": mature,
        "experiments": len(list(settings.experiments_dir().glob("*")))
        if settings.experiments_dir().exists()
        else 0,
        "ledger_path": str(settings.ledger_path()),
        "outcomes_path": str(settings.outcomes_path()),
        "primary_horizon": settings.primary_horizon,
    }
