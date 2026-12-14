"""Trend-strength scoring, direction and category classification.

Design
------
Strength and direction are **separate variables**:

* ``direction`` is the sign of a weighted consensus of signed indicators
  (EMA separation, ATR-scaled slope, +DI/-DI balance, Aroon oscillator,
  displacement/ATR).  It is ``BULL``, ``BEAR`` or ``NEUTRAL``.
* ``score`` is a 0-100 index built from the *magnitude* of eleven bounded
  components.  A strong bearish trend scores just as high as a strong bullish
  one; the direction column says which it is.  Therefore a strong bearish trend
  can never be labelled bullish.

The score is an aggregate, not a probability.  Each component is mapped to
``[0, 1]`` with a fixed, documented transform, so the score at row ``t`` depends
only on row ``t``.  The five **category cut points** are the only fitted part:
they are quantiles of the score on the training window and are frozen before the
first out-of-sample origin (optionally refitted, but only on data available at
that origin).  That is why the category is a calibrated statement about this
market's own history rather than an arbitrary ADX threshold such as 25.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import DEFAULT_CATEGORIES, TrendSettings, TrendConfigError

#: The eleven components of the strength score, in documentation order.
COMPONENTS: Tuple[str, ...] = (
    "adx",
    "adxr",
    "aroon",
    "efficiency",
    "choppiness",
    "ema_separation",
    "slope_atr",
    "r_squared",
    "persistence",
    "directional_movement",
    "displacement",
)

#: Directional components, signed before weighting.
DIRECTION_COMPONENTS: Tuple[str, ...] = (
    "ema_separation",
    "slope_atr",
    "directional_movement",
    "aroon",
    "displacement",
)


def _tanh_scale(values: pd.Series, scale: float) -> pd.Series:
    scale = float(scale)
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    return np.tanh(values.astype("float64") / scale)


def score_components(
    indicators: pd.DataFrame, settings: TrendSettings
) -> pd.DataFrame:
    """Bounded ``[0, 1]`` components.  Higher always means *more trend*."""
    cfg = settings.score
    out = pd.DataFrame(index=indicators.index)

    out["adx"] = (indicators["adx"] / float(cfg["adx_full_scale"])).clip(0.0, 1.0)
    out["adxr"] = (indicators["adxr"] / float(cfg["adxr_full_scale"])).clip(0.0, 1.0)
    out["aroon"] = (indicators["aroon_osc"].abs() / 100.0).clip(0.0, 1.0)
    out["efficiency"] = indicators["efficiency_ratio"].clip(0.0, 1.0)
    # Choppiness 38.2 is the classic "trending" line and 61.8 the "choppy" line.
    out["choppiness"] = ((61.8 - indicators["choppiness"]) / (61.8 - 38.2)).clip(0.0, 1.0)
    out["ema_separation"] = _tanh_scale(
        indicators["ema_separation"].abs(), cfg["ema_separation_scale"]
    )
    out["slope_atr"] = _tanh_scale(
        indicators["ma_slope_atr"].abs(), cfg["slope_atr_scale"]
    )
    out["r_squared"] = indicators["trend_r2"].clip(0.0, 1.0)
    out["persistence"] = indicators["trend_persistence"].clip(0.0, 1.0)
    out["directional_movement"] = indicators["directional_strength"].abs().clip(0.0, 1.0)
    out["displacement"] = _tanh_scale(
        indicators["displacement_atr"].abs(), cfg["displacement_scale"]
    )
    return out


def direction_components(
    indicators: pd.DataFrame, settings: TrendSettings
) -> pd.DataFrame:
    """Signed ``[-1, 1]`` consensus components for the direction vote."""
    cfg = settings.score
    out = pd.DataFrame(index=indicators.index)
    out["ema_separation"] = _tanh_scale(
        indicators["ema_separation"], cfg["ema_separation_scale"]
    )
    out["slope_atr"] = _tanh_scale(
        indicators["ma_slope_atr"], cfg["slope_atr_scale"]
    )
    out["directional_movement"] = indicators["directional_strength"].clip(-1.0, 1.0)
    out["aroon"] = (indicators["aroon_osc"] / 100.0).clip(-1.0, 1.0)
    out["displacement"] = _tanh_scale(
        indicators["displacement_atr"], cfg["displacement_scale"]
    )
    return out


def trend_score(indicators: pd.DataFrame, settings: TrendSettings) -> pd.Series:
    """The 0-100 aggregate strength index (direction-agnostic)."""
    components = score_components(indicators, settings)
    weights = settings.score["weights"]
    total = sum(float(weights.get(name, 0.0)) * components[name] for name in COMPONENTS)
    out = (100.0 * total).clip(0.0, 100.0)
    out.name = "trend_score"
    return out


def direction_vote(indicators: pd.DataFrame, settings: TrendSettings) -> pd.Series:
    """Signed weighted consensus in ``[-1, 1]``."""
    components = direction_components(indicators, settings)
    weights = settings.score["direction_weights"]
    total = sum(
        float(weights.get(name, 0.0)) * components[name] for name in DIRECTION_COMPONENTS
    )
    out = total.clip(-1.0, 1.0)
    out.name = "direction_vote"
    return out


def trend_direction(
    indicators: pd.DataFrame, settings: TrendSettings
) -> pd.Series:
    """``BULL`` / ``BEAR`` / ``NEUTRAL`` from the consensus vote.

    ``NEUTRAL`` is not "no information": it means the consensus is inside the
    configured dead band, which is the operational definition of a ranging
    market used by the targets.
    """
    vote = direction_vote(indicators, settings)
    band = float(settings.score["neutral_band"])
    out = pd.Series("NEUTRAL", index=indicators.index, dtype="object")
    out.loc[vote > band] = "BULL"
    out.loc[vote < -band] = "BEAR"
    out.loc[vote.isna()] = None
    out.name = "trend_direction"
    return out


def direction_confidence(indicators: pd.DataFrame, settings: TrendSettings) -> pd.Series:
    """``|vote|`` scaled into ``[0, 1]``; a display confidence, not a probability."""
    return direction_vote(indicators, settings).abs().clip(0.0, 1.0).rename(
        "direction_confidence"
    )


# --------------------------------------------------------------------------------------
# Category cut points
# --------------------------------------------------------------------------------------
def calibrate_thresholds(
    scores: pd.Series, settings: TrendSettings
) -> List[float]:
    """Category cut points from the **training** score distribution.

    Falls back to the configured thresholds when calibration is disabled or
    there are too few finite scores.  The result is always strictly increasing
    and inside ``[0, 100]``.
    """
    categories = settings.categories
    configured = [float(t) for t in settings.classification["thresholds"]]
    if not settings.classification.get("calibrate_on_training", True):
        return configured

    values = pd.to_numeric(scores, errors="coerce").dropna().to_numpy(dtype="float64")
    minimum = max(50, len(categories) * 20)
    if values.size < minimum:
        return configured
    quantiles = [float(q) for q in settings.classification["calibration_quantiles"]]
    cut = np.quantile(values, quantiles)
    cut = np.clip(cut, 0.0, 100.0)
    # Strict monotonicity: duplicated quantiles happen when the score is discrete
    # (e.g. a flat market pinned at 0).  Nudge upward rather than silently
    # collapsing two categories into one.
    for i in range(1, len(cut)):
        if cut[i] <= cut[i - 1]:
            cut[i] = min(100.0, cut[i - 1] + 1e-6)
    return [float(v) for v in cut]


def category_from_score(
    scores: pd.Series | float,
    thresholds: Sequence[float],
    categories: Sequence[str] = DEFAULT_CATEGORIES,
) -> pd.Series | Optional[str]:
    """Map a score to a category using ``np.searchsorted`` on ``thresholds``.

    A ``Series`` in returns a ``Series`` out; a scalar in returns a scalar out.
    ``NaN`` stays missing rather than silently becoming the weakest class.
    """
    cats = list(categories)
    cuts = np.asarray([float(t) for t in thresholds], dtype="float64")

    if isinstance(scores, pd.Series):
        values = scores.astype("float64")
        positions = np.searchsorted(cuts, values.to_numpy(dtype="float64"), side="right")
        positions = np.clip(positions, 0, len(cats) - 1)
        out = pd.Series(
            [cats[int(p)] if np.isfinite(v) else None for p, v in zip(positions, values)],
            index=values.index,
            dtype="object",
        )
        out.name = "trend_category"
        return out

    value = float(scores)
    if not np.isfinite(value):
        return None
    position = int(np.clip(np.searchsorted(cuts, value, side="right"), 0, len(cats) - 1))
    return cats[position]


def category_label(category: Optional[str], direction: Optional[str], *, ranging_category: str = "Very Weak") -> str:
    """Human label that keeps strength and direction separate and honest."""
    if category is None or direction is None:
        return "N/A"
    if str(direction) == "NEUTRAL" or str(category) == str(ranging_category):
        return "Neutral / ranging"
    if str(direction) == "BULL":
        return f"{category} bullish"
    if str(direction) == "BEAR":
        return f"{category} bearish"
    return f"{category} ({direction})"


def label_frame(
    indicators: pd.DataFrame,
    thresholds: Sequence[float],
    settings: TrendSettings,
) -> pd.DataFrame:
    """The full causal state at every bar: score, direction, category, label."""
    score = trend_score(indicators, settings)
    direction = trend_direction(indicators, settings)
    category = category_from_score(score, thresholds, settings.categories)
    out = pd.DataFrame(
        {
            "trend_score": score,
            "trend_direction": direction,
            "trend_category": category,
            "direction_vote": direction_vote(indicators, settings),
            "direction_confidence": direction_confidence(indicators, settings),
        },
        index=indicators.index,
    )
    out["trend_label"] = [
        category_label(c, d, ranging_category=settings.targets["ranging_category"])
        for c, d in zip(out["trend_category"], out["trend_direction"])
    ]
    return out


def is_strong(category: Optional[str], settings: TrendSettings) -> bool:
    return category is not None and str(category) in set(settings.classification["strong_categories"])


def strong_threshold_score(thresholds: Sequence[float], settings: TrendSettings) -> float:
    """Lowest score that maps to a configured ``strong_categories`` member."""
    cats = list(settings.categories)
    strong = set(settings.classification["strong_categories"])
    for index, name in enumerate(cats):
        if name in strong:
            return 0.0 if index == 0 else float(thresholds[index - 1])
    return 100.0


def describe_state(row: Mapping[str, Any]) -> str:
    """One-sentence interpretation used by the API and the page."""
    label = row.get("trend_label") or "N/A"
    score = row.get("trend_score")
    if score is None or not np.isfinite(float(score)):
        return "The trend state is unavailable: not enough history or non-finite inputs."
    return (
        f"{label}: strength {float(score):.1f}/100, direction "
        f"{row.get('trend_direction', 'N/A')}."
    )
