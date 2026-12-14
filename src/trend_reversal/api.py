"""Stable read-only API for downstream confirmation panels.

The API exposes probabilities and a risk class.  It never emits an order, and
``for_signal_engine`` explicitly returns ``action: none`` so callers cannot
mistake a confirmation for a signal change.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from .config import TrendReversalSettings, settings_from_config
from .ledger import read_outcomes, read_predictions
from .reporting import current_assessment, directional_probabilities, probability_sets

API_FIELDS = (
    "trend",
    "origin_trend",
    "timestamp",
    "as_of_timestamp",
    "expected_direction",
    "horizon",
    "horizon_bars",
    "prob_reversal",
    "model_confidence",
    "trend_strength",
    "risk_class",
    "stage",
)


class TrendReversalAPI:
    def __init__(
        self,
        cfg: Any = None,
        settings: Optional[TrendReversalSettings] = None,
    ) -> None:
        self.settings = settings or settings_from_config(cfg)
        self.cfg = cfg
        self._predictions = pd.DataFrame()
        self._outcomes = pd.DataFrame()
        self.refresh()

    def refresh(self) -> None:
        self._predictions = read_predictions(self.settings)
        self._outcomes = read_outcomes(self.settings)

    @property
    def predictions(self) -> pd.DataFrame:
        return self._predictions

    @property
    def outcomes(self) -> pd.DataFrame:
        return self._outcomes

    def available(self) -> bool:
        return not self._predictions.empty

    def snapshot(
        self,
        ohlcv: Optional[pd.DataFrame] = None,
        *,
        horizon: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        result = current_assessment(
            ohlcv if ohlcv is not None else pd.DataFrame(),
            self.settings,
            predictions=self._predictions,
            horizon=horizon,
            model=model,
            cfg=self.cfg,
        )
        # ``horizon`` is the stable public alias; the ledger view spells it
        # ``horizon_label``.  Both are kept so a caller never has to guess.
        result["horizon"] = result.get("horizon_label")
        result["api_fields"] = list(API_FIELDS)
        result["directions"] = (
            directional_probabilities(result).to_dict("records") if result.get("available") else []
        )
        result["probability_set"] = probability_sets(result) if result.get("available") else {}
        result["research_only"] = True
        return result

    def for_signal_engine(
        self,
        ohlcv: Optional[pd.DataFrame] = None,
        *,
        horizon: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Confirmation-only payload; never a signal or an order."""
        snap = self.snapshot(ohlcv, horizon=horizon)
        return {
            "action": "none",
            "trend": snap.get("trend"),
            "origin_trend": snap.get("origin_trend"),
            "as_of_timestamp": snap.get("as_of_timestamp"),
            "expected_direction": snap.get("expected_direction"),
            "horizon": snap.get("horizon_label"),
            "prob_reversal": snap.get("prob_reversal"),
            "risk_class": snap.get("risk_class"),
            "available": bool(snap.get("available")),
            "note": "Confirmation layer only. Existing signals and risk settings are unchanged.",
        }


def get_trend_reversal(
    horizon: Optional[str] = None,
    *,
    cfg: Any = None,
    ohlcv: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    api = TrendReversalAPI(cfg=cfg)
    return api.snapshot(ohlcv, horizon=horizon)


def api_documentation() -> pd.DataFrame:
    descriptions = {
        "trend": "Current causal trend state at the last closed candle",
        "origin_trend": "Trend stored at the ledger origin; probabilities are conditional on it",
        "timestamp": "Ledger origin timestamp, distinct from the outcome timestamp",
        "as_of_timestamp": "Timestamp of the current causal trend reading",
        "expected_direction": "Most likely next state among the outcomes allowed for this trend",
        "horizon": "Stable alias of horizon_label; forward horizon, not lookback",
        "horizon_bars": "Forward candle count implied by the configured bar duration",
        "prob_reversal": "Calibrated probability of a confirmed reversal within the horizon",
        "model_confidence": "1 minus normalised entropy of the probability vector; not accuracy",
        "trend_strength": "Trend Intelligence score at the origin, where available",
        "risk_class": "Very Low / Low / Moderate / High / Very High from configured bands",
        "stage": "continuation / weakening / potential reversal / confirmed reversal",
    }
    return pd.DataFrame(
        [{"field": key, "meaning": descriptions[key]} for key in API_FIELDS]
    )


__all__ = [
    "API_FIELDS",
    "TrendReversalAPI",
    "api_documentation",
    "get_trend_reversal",
]
