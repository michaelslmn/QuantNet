"""Read-only API for the latest expected-return forecast.

The API answers one question: *what did the model say at the last causal
origin?*  It reads the durable ledger, applies a causal cutoff, and never
refits or rewrites anything.  A stale forecast is returned with
``is_stale=True`` rather than silently replaced.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import ExpectedReturnSettings, settings_from_config
from .ledger import join_predictions_outcomes, read_outcomes, read_predictions
from .reporting import latest_forecast, resolve_cutoff


@dataclass
class ExpectedReturnSnapshot:
    as_of: str
    horizon_label: str
    horizon_bars: int
    model: str
    predicted_log_return: float
    predicted_simple_return: float
    direction: str
    prob_up: float
    prob_neutral: float
    prob_down: float
    forecast_uncertainty: float
    interval_low: float
    interval_high: float
    sigma_method: Optional[str]
    experiment_id: Optional[str]
    model_version: Optional[str]
    origin_timestamp: Optional[str]
    forecast_end: Optional[str]
    is_stale: bool
    age_bars: Optional[int]
    actual_log_return: Optional[float] = None
    matured: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _row_float(row: pd.Series, key: str) -> float:
    value = row.get(key)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


class ExpectedReturnAPI:
    """Ledger-backed forecast lookup with an explicit causal cutoff."""

    def __init__(
        self,
        settings: Optional[ExpectedReturnSettings] = None,
        *,
        predictions: Optional[pd.DataFrame] = None,
        outcomes: Optional[pd.DataFrame] = None,
    ) -> None:
        self.settings = settings or settings_from_config()
        self._predictions = predictions
        self._outcomes = outcomes

    # -- data ------------------------------------------------------------------
    @property
    def predictions(self) -> pd.DataFrame:
        if self._predictions is None:
            self._predictions = read_predictions(self.settings)
        return self._predictions

    @property
    def outcomes(self) -> pd.DataFrame:
        if self._outcomes is None:
            self._outcomes = read_outcomes(self.settings)
        return self._outcomes

    def _joined(self) -> pd.DataFrame:
        return join_predictions_outcomes(self.predictions, self.outcomes)

    # -- query -----------------------------------------------------------------
    def latest(
        self,
        *,
        horizon: Optional[str] = None,
        model: Optional[str] = None,
        as_of: Any = None,
        max_age_bars: Optional[int] = None,
    ) -> ExpectedReturnSnapshot:
        joined = self._joined()
        if joined.empty:
            raise LookupError(
                "the expected-return ledger is empty; run the walk-forward first"
            )
        horizon_label = horizon or self.settings.primary_horizon
        self.settings.horizon(horizon_label)
        frame = joined
        if as_of is not None:
            cutoff = resolve_cutoff(as_of)
            origins = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
            frame = frame.loc[origins.notna() & (origins <= cutoff)]
        row = latest_forecast(frame, horizon_label=horizon_label, model=model)
        if row is None:
            raise LookupError(
                f"no forecast for horizon {horizon_label!r}"
                + (f" and model {model!r}" if model else "")
            )
        origin = pd.Timestamp(row["timestamp"])
        reference = (
            resolve_cutoff(as_of) if as_of is not None else pd.Timestamp(row["timestamp"])
        )
        age_bars = None
        if as_of is not None:
            age_bars = int(
                max(
                    0,
                    round(
                        (reference - origin).total_seconds()
                        / 60.0
                        / float(self.settings.bar_minutes)
                    ),
                )
            )
        limit = (
            int(max_age_bars)
            if max_age_bars is not None
            else int(self.settings.raw.get("api", {}).get("max_age_bars", 8))
        )
        notes: List[str] = []
        if age_bars is not None and age_bars > limit:
            notes.append(
                f"forecast is {age_bars} bars old; the configured staleness limit is {limit}"
            )
        matured = bool(pd.notna(row.get("actual_log_return")))
        return ExpectedReturnSnapshot(
            as_of=reference.isoformat(),
            horizon_label=str(row.get("horizon_label")),
            horizon_bars=int(row.get("horizon_bars")),
            model=str(row.get("model")),
            predicted_log_return=_row_float(row, "predicted_log_return"),
            predicted_simple_return=_row_float(row, "predicted_simple_return"),
            direction=str(row.get("predicted_direction")),
            prob_up=_row_float(row, "prob_up"),
            prob_neutral=_row_float(row, "prob_neutral"),
            prob_down=_row_float(row, "prob_down"),
            forecast_uncertainty=_row_float(row, "forecast_uncertainty"),
            interval_low=_row_float(row, "interval_low"),
            interval_high=_row_float(row, "interval_high"),
            sigma_method=(
                str(row.get("sigma_method")) if pd.notna(row.get("sigma_method")) else None
            ),
            experiment_id=(
                str(row.get("experiment_id"))
                if pd.notna(row.get("experiment_id"))
                else None
            ),
            model_version=(
                str(row.get("model_version"))
                if pd.notna(row.get("model_version"))
                else None
            ),
            origin_timestamp=origin.isoformat(),
            forecast_end=(
                pd.Timestamp(row["forecast_end"]).isoformat()
                if pd.notna(row.get("forecast_end"))
                else None
            ),
            is_stale=bool(age_bars is not None and age_bars > limit),
            age_bars=age_bars,
            actual_log_return=(
                _row_float(row, "actual_log_return") if matured else None
            ),
            matured=matured,
            notes=notes,
        )

    def latest_all(
        self, *, as_of: Any = None, model: Optional[str] = None
    ) -> List[ExpectedReturnSnapshot]:
        out: List[ExpectedReturnSnapshot] = []
        for horizon in self.settings.horizons:
            try:
                out.append(
                    self.latest(
                        horizon=horizon.label, model=model, as_of=as_of
                    )
                )
            except LookupError:
                continue
        return out


def get_expected_return(
    *,
    horizon: Optional[str] = None,
    model: Optional[str] = None,
    as_of: Any = None,
    settings: Optional[ExpectedReturnSettings] = None,
) -> Dict[str, Any]:
    """Convenience wrapper returning a plain dictionary."""
    api = ExpectedReturnAPI(settings)
    return api.latest(horizon=horizon, model=model, as_of=as_of).to_dict()


def api_documentation() -> pd.DataFrame:
    rows = [
        {
            "function": "ExpectedReturnAPI.latest",
            "input": "horizon, model, as_of, max_age_bars",
            "output": "ExpectedReturnSnapshot",
            "causality": "reads origins <= as_of only; never refits",
        },
        {
            "function": "get_expected_return",
            "input": "horizon, model, as_of, settings",
            "output": "dict",
            "causality": "same as ExpectedReturnAPI.latest",
        },
        {
            "function": "ExpectedReturnAPI.latest_all",
            "input": "as_of, model",
            "output": "list[ExpectedReturnSnapshot]",
            "causality": "one snapshot per configured horizon",
        },
    ]
    return pd.DataFrame(rows)
