"""Standardised read-only API for other QuantNet modules.

The API exposes the names the integration brief asks for::

    trend_strength_score
    trend_direction
    trend_strength_category
    prob_strengthening
    prob_weakening
    prob_continuation
    prob_reversal
    forecast_horizon
    forecast_uncertainty

plus the surrounding provenance a risk or signal module needs in order to decide
whether to trust a value: timestamp, age, model, version, HMM regime, the score
interval and whether the forecast is stale.

What it is not
--------------
* It never changes an existing signal, position or risk limit.  Consuming modules
  must opt in, and any new trading rule needs its own backtest.
* It never refits.  It reads the immutable ledger written by
  :func:`src.trend_intelligence.walk_forward.run_walk_forward`.
* ``P(continuation)`` and ``P(reversal)`` are ``NaN`` when the origin direction is
  ``NEUTRAL``; there is no trend to continue.  Callers must handle that rather
  than treating ``NaN`` as zero.
* Probabilities are model outputs, not certainties.  The API also returns
  ``calibration_active`` so a consumer can tell whether isotonic calibration was
  applied to that row.

Example
-------
>>> from src.trend_intelligence.api import TrendIntelligenceAPI
>>> api = TrendIntelligenceAPI()
>>> snap = api.snapshot(horizon="6h")
>>> snap["trend_strength_score"], snap["trend_direction"]
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..config import Config, load_config
from .classification import category_label
from .config import TrendSettings, settings_from_config
from .ledger import (
    ledger_meta,
    read_outcomes,
    read_predictions,
)

API_FIELDS: tuple[str, ...] = (
    "trend_strength_score",
    "trend_direction",
    "trend_strength_category",
    "prob_strengthening",
    "prob_weakening",
    "prob_continuation",
    "prob_reversal",
    "forecast_horizon",
    "forecast_uncertainty",
)


def _as_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


@dataclass
class TrendSnapshot:
    """One standardized reading.  Missing values are ``None`` / ``NaN``."""

    timestamp: Optional[str] = None
    forecast_end: Optional[str] = None
    forecast_horizon: Optional[str] = None
    horizon_bars: Optional[int] = None
    trend_strength_score: float = float("nan")
    trend_direction: Optional[str] = None
    trend_strength_category: Optional[str] = None
    trend_label: Optional[str] = None
    prob_strengthening: float = float("nan")
    prob_weakening: float = float("nan")
    prob_stable: float = float("nan")
    prob_continuation: float = float("nan")
    prob_reversal: float = float("nan")
    prob_ranging: float = float("nan")
    prob_bear: float = float("nan")
    prob_neutral: float = float("nan")
    prob_bull: float = float("nan")
    prob_regime_transition: float = float("nan")
    expected_delta_score: float = float("nan")
    forecast_uncertainty: float = float("nan")
    interval_low: float = float("nan")
    interval_high: float = float("nan")
    btc_price: float = float("nan")
    current_score: float = float("nan")
    current_direction: Optional[str] = None
    current_category: Optional[str] = None
    model: Optional[str] = None
    model_version: Optional[str] = None
    experiment_id: Optional[str] = None
    config_hash: Optional[str] = None
    hmm_regime: Optional[str] = None
    hmm_probabilities: Dict[str, float] = field(default_factory=dict)
    calibration_active: bool = False
    age_bars: Optional[int] = None
    # ``None`` means "not checked": no candle timestamp was supplied.  ``True``
    # is reserved for a prediction that exists but is too old, and for the
    # unavailable fallback.  Conflating the two made every snapshot look stale.
    stale: Optional[bool] = None
    available: bool = False
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["probabilities_sum"] = {
            "strength": _nan_sum(
                [self.prob_strengthening, self.prob_stable, self.prob_weakening]
            ),
            "direction_outcome": _nan_sum(
                [self.prob_continuation, self.prob_reversal, self.prob_ranging]
            ),
            "future_direction": _nan_sum([self.prob_bear, self.prob_neutral, self.prob_bull]),
        }
        return data

    def as_features(self) -> Dict[str, Any]:
        """Only the documented integration fields, safe to hand to a signal engine."""
        data = self.to_dict()
        return {name: data.get(name) for name in API_FIELDS}


def _nan_sum(values: Sequence[Any]) -> Optional[float]:
    numbers = [_as_float(v) for v in values]
    finite = [v for v in numbers if np.isfinite(v)]
    return float(sum(finite)) if finite else None


class TrendIntelligenceAPI:
    """Read-only consumer API over the persisted trend-intelligence ledger."""

    def __init__(
        self,
        cfg: Optional[Config] = None,
        settings: Optional[TrendSettings] = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.settings = settings or settings_from_config(self.cfg)
        self._predictions: Optional[pd.DataFrame] = None
        self._outcomes: Optional[pd.DataFrame] = None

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

    def refresh(self) -> None:
        self._predictions = None
        self._outcomes = None

    def available(self) -> bool:
        return not self.predictions.empty

    def meta(self) -> Dict[str, Any]:
        return ledger_meta(self.settings)

    # -- selection -------------------------------------------------------------
    def latest_prediction(
        self,
        *,
        horizon: Optional[str] = None,
        model: Optional[str] = None,
        as_of: Optional[Any] = None,
    ) -> Optional[pd.Series]:
        frame = self.predictions
        if frame.empty:
            return None
        if horizon is not None:
            frame = frame.loc[frame["horizon_label"] == str(horizon)]
        if model is not None:
            frame = frame.loc[frame["model"] == str(model)]
        elif not frame.empty:
            # The default reading prefers a learned model; the persistence
            # baseline is still available explicitly and is what the page
            # compares against.
            learned = frame.loc[frame["model"] != "persistence"]
            if not learned.empty:
                frame = learned
        if as_of is not None:
            cutoff = pd.Timestamp(as_of)
            if cutoff.tzinfo is None:
                cutoff = cutoff.tz_localize("UTC")
            frame = frame.loc[pd.to_datetime(frame["timestamp"], utc=True) <= cutoff]
        if frame.empty:
            return None
        return frame.sort_values("timestamp").iloc[-1]

    def snapshot(
        self,
        *,
        horizon: Optional[str] = None,
        model: Optional[str] = None,
        as_of: Optional[Any] = None,
        last_candle_timestamp: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Return the standardised dictionary for the freshest matching forecast.

        ``last_candle_timestamp`` is optional.  When supplied, the snapshot's
        ``age_bars`` and ``stale`` are computed against it and ``stale`` is true
        once the age exceeds ``api.max_age_bars``.
        """
        requested_horizon = horizon or self.settings.api.get("default_horizon") or self.settings.primary_horizon
        row = self.latest_prediction(horizon=requested_horizon, model=model, as_of=as_of)
        if row is None:
            fallback = TrendSnapshot(
                forecast_horizon=requested_horizon,
                available=False,
                stale=True,
                note=(
                    "no prediction for this horizon/model in the ledger; run "
                    "experiments/run_trend_intelligence.py first"
                ),
            )
            return fallback.to_dict()

        import json

        probabilities: Dict[str, float] = {}
        raw = row.get("hmm_probabilities_json")
        if isinstance(raw, str) and raw.strip():
            try:
                probabilities = {
                    str(k): float(v) for k, v in json.loads(raw).items()
                }
            except (json.JSONDecodeError, TypeError, ValueError):
                probabilities = {}

        snapshot = TrendSnapshot(
            timestamp=str(row.get("timestamp")),
            forecast_end=str(row.get("forecast_end")),
            forecast_horizon=str(row.get("horizon_label")),
            horizon_bars=int(row.get("horizon_bars")) if pd.notna(row.get("horizon_bars")) else None,
            trend_strength_score=_as_float(row.get("predicted_score")),
            trend_direction=_clean(row.get("predicted_direction")),
            trend_strength_category=_clean(row.get("predicted_category")),
            trend_label=_clean(row.get("predicted_label")),
            prob_strengthening=_as_float(row.get("prob_strengthening")),
            prob_weakening=_as_float(row.get("prob_weakening")),
            prob_stable=_as_float(row.get("prob_stable")),
            prob_continuation=_as_float(row.get("prob_continuation")),
            prob_reversal=_as_float(row.get("prob_reversal")),
            prob_ranging=_as_float(row.get("prob_ranging")),
            prob_bear=_as_float(row.get("prob_bear")),
            prob_neutral=_as_float(row.get("prob_neutral")),
            prob_bull=_as_float(row.get("prob_bull")),
            prob_regime_transition=_as_float(row.get("hmm_prob_transition")),
            expected_delta_score=_as_float(row.get("expected_delta_score")),
            forecast_uncertainty=_as_float(row.get("forecast_uncertainty")),
            interval_low=_as_float(row.get("interval_low")),
            interval_high=_as_float(row.get("interval_high")),
            btc_price=_as_float(row.get("btc_price")),
            current_score=_as_float(row.get("current_score")),
            current_direction=_clean(row.get("current_direction")),
            current_category=_clean(row.get("current_category")),
            model=_clean(row.get("model")),
            model_version=_clean(row.get("model_version")),
            experiment_id=_clean(row.get("experiment_id")),
            config_hash=_clean(row.get("config_hash")),
            hmm_regime=_clean(row.get("hmm_regime")),
            hmm_probabilities=probabilities,
            calibration_active=bool(row.get("calibration_active")),
            available=True,
        )

        if last_candle_timestamp is not None:
            prediction_time = pd.Timestamp(row.get("timestamp"))
            candle_time = pd.Timestamp(last_candle_timestamp)
            if prediction_time.tzinfo is None:
                prediction_time = prediction_time.tz_localize("UTC")
            if candle_time.tzinfo is None:
                candle_time = candle_time.tz_localize("UTC")
            bar_minutes = max(1, int(self.settings.bar_minutes))
            age = int((candle_time - prediction_time) / pd.Timedelta(minutes=bar_minutes))
            snapshot.age_bars = age
            snapshot.stale = bool(age > int(self.settings.api.get("max_age_bars", 8)))
            if snapshot.stale:
                snapshot.note = (
                    f"latest {snapshot.forecast_horizon} prediction is {age} bars old "
                    f"(max {self.settings.api.get('max_age_bars')}); rerun the walk-forward"
                )
        else:
            snapshot.note = (
                "freshness not checked; pass last_candle_timestamp to compute age and "
                "staleness"
            )
        return snapshot.to_dict()

    # -- convenience -----------------------------------------------------------
    def trend_strength_score(self, horizon: Optional[str] = None) -> float:
        return _as_float(self.snapshot(horizon=horizon).get("trend_strength_score"))

    def trend_direction(self, horizon: Optional[str] = None) -> Optional[str]:
        return self.snapshot(horizon=horizon).get("trend_direction")

    def trend_strength_category(self, horizon: Optional[str] = None) -> Optional[str]:
        return self.snapshot(horizon=horizon).get("trend_strength_category")

    def prob_strengthening(self, horizon: Optional[str] = None) -> float:
        return _as_float(self.snapshot(horizon=horizon).get("prob_strengthening"))

    def prob_weakening(self, horizon: Optional[str] = None) -> float:
        return _as_float(self.snapshot(horizon=horizon).get("prob_weakening"))

    def prob_continuation(self, horizon: Optional[str] = None) -> float:
        return _as_float(self.snapshot(horizon=horizon).get("prob_continuation"))

    def prob_reversal(self, horizon: Optional[str] = None) -> float:
        return _as_float(self.snapshot(horizon=horizon).get("prob_reversal"))

    def forecast_uncertainty(self, horizon: Optional[str] = None) -> float:
        return _as_float(self.snapshot(horizon=horizon).get("forecast_uncertainty"))

    def forecast_horizon(self) -> Optional[str]:
        return self.snapshot().get("forecast_horizon")

    def for_signal_engine(self, horizon: Optional[str] = None) -> Dict[str, Any]:
        """Documented fields plus staleness -- nothing here alters an existing signal."""
        snapshot = self.snapshot(horizon=horizon)
        features = {name: snapshot.get(name) for name in API_FIELDS}
        features.update(
            {
                "available": snapshot.get("available"),
                "stale": snapshot.get("stale"),
                "timestamp": snapshot.get("timestamp"),
                "model": snapshot.get("model"),
                "model_version": snapshot.get("model_version"),
                "calibration_active": snapshot.get("calibration_active"),
            }
        )
        return features


def _clean(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value)
    return text if text and text.lower() != "nan" else None


def get_trend_intelligence(
    horizon: Optional[str] = None,
    *,
    cfg: Optional[Config] = None,
    last_candle_timestamp: Optional[Any] = None,
) -> Dict[str, Any]:
    """Module-level convenience wrapper used by other QuantNet modules."""
    api = TrendIntelligenceAPI(cfg=cfg)
    return api.snapshot(horizon=horizon, last_candle_timestamp=last_candle_timestamp)


def api_documentation() -> pd.DataFrame:
    rows = [
        ("trend_strength_score", "predicted 0-100 strength at the horizon", "0-100", "regression"),
        ("trend_direction", "predicted BEAR / NEUTRAL / BULL", "class", "3-class"),
        ("trend_strength_category", "predicted strength category", "5 ordered classes", "5-class"),
        ("prob_strengthening", "P(score rises by the strength threshold)", "0-1", "class probability"),
        ("prob_weakening", "P(score falls by the strength threshold)", "0-1", "class probability"),
        ("prob_continuation", "P(direction persists); NaN for a neutral origin", "0-1", "conditional"),
        ("prob_reversal", "P(direction flips); NaN for a neutral origin", "0-1", "conditional"),
        ("forecast_horizon", "configured horizon label", "1h..24h", "metadata"),
        ("forecast_uncertainty", "normal-equivalent marginal residual sigma", "score points", "uncertainty"),
        ("prob_ranging", "P(future direction is NEUTRAL)", "0-1", "class probability"),
        ("prob_regime_transition", "HMM probability the volatility state changes next bar", "0-1", "regime"),
    ]
    return pd.DataFrame(rows, columns=["field", "definition", "unit", "type"])
