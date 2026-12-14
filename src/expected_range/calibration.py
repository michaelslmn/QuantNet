"""Joint split-conformal calibration for future high-low intervals.

A prediction interval for a future trading range must contain **both** extremes.
For a raw interval ``[L, U]`` and realised extremes ``[l, h]`` the joint
nonconformity score is::

    s = max(h - U, L - l)

A positive ``s`` measures how far an extreme escaped its boundary.  At origin
``t`` the conformal correction is the finite-sample upper quantile of scores
from forecasts whose horizon had already matured **at or before ``t``**.  The
corrected interval is ``[L - c, U + c]``.  No future outcome can enter ``c``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class CalibrationRecord:
    prediction_id: str
    outcome_timestamp: pd.Timestamp
    raw_lower: float
    raw_upper: float
    lower: float
    upper: float
    actual_low: float
    actual_high: float
    interval_score: float
    upper_hit: bool
    lower_hit: bool
    joint_hit: bool
    calibrated: bool
    method: str


@dataclass
class ConformalState:
    coverage: float
    min_samples: int
    selection_window: int
    scores: Deque[float] = field(default_factory=lambda: deque(maxlen=100000))
    records: Deque[CalibrationRecord] = field(
        default_factory=lambda: deque(maxlen=100000)
    )

    def add(self, record: CalibrationRecord) -> None:
        score = joint_score(record.raw_lower, record.raw_upper, record.actual_low, record.actual_high)
        if not np.isfinite(score):
            return
        self.scores.append(float(score))
        self.records.append(record)

    def correction(self) -> Optional[float]:
        if len(self.scores) < int(self.min_samples):
            return None
        return conformal_quantile(list(self.scores), float(self.coverage))

    def recent_mean_score(self) -> Optional[float]:
        if not self.records:
            return None
        window = list(self.records)[-int(self.selection_window) :]
        values = [float(record.interval_score) for record in window if np.isfinite(record.interval_score)]
        if not values:
            return None
        return float(np.mean(values))

    def n_records(self) -> int:
        return len(self.records)


def joint_score(raw_lower: float, raw_upper: float, actual_low: float, actual_high: float) -> float:
    if not all(np.isfinite(value) for value in (raw_lower, raw_upper, actual_low, actual_high)):
        return float("nan")
    return float(max(actual_high - raw_upper, raw_lower - actual_low))


def conformal_quantile(scores: Sequence[float], coverage: float) -> float:
    """Finite-sample conformal quantile with no interpolation."""
    values = sorted(float(value) for value in scores if np.isfinite(value))
    if not values:
        return float("nan")
    n = len(values)
    # Smallest index whose rank is at least ceil((n+1) * coverage).
    rank = int(math.ceil((n + 1) * float(coverage)))
    rank = max(1, min(rank, n))
    return float(values[rank - 1])


def one_sided_interval_score(lower: float, upper: float, actual: float, alpha: float) -> float:
    width = float(upper) - float(lower)
    penalty = (2.0 / float(alpha)) * (
        max(float(lower) - float(actual), 0.0)
        + max(float(actual) - float(upper), 0.0)
    )
    return float(width + penalty)


def joint_interval_score(
    lower: float, upper: float, actual_low: float, actual_high: float, alpha: float
) -> Dict[str, float]:
    """Average the upper-extreme and lower-extreme interval scores."""
    up = one_sided_interval_score(lower, upper, actual_high, alpha)
    down = one_sided_interval_score(lower, upper, actual_low, alpha)
    return {
        "interval_score": 0.5 * (up + down),
        "upper_interval_score": up,
        "lower_interval_score": down,
    }


def apply_correction(
    raw_lower: float, raw_upper: float, correction: Optional[float]
) -> tuple[float, float]:
    if correction is None or not np.isfinite(correction):
        return float(raw_lower), float(raw_upper)
    lower = float(raw_lower) - float(correction)
    upper = float(raw_upper) + float(correction)
    if upper < lower:
        midpoint = 0.5 * (lower + upper)
        lower = upper = midpoint
    return lower, upper
