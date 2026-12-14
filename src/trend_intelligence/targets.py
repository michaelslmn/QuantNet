"""Forward-looking targets for trend-strength forecasting.

Every function here is a function of bars **after** the origin.  These columns are
never used as features; :mod:`src.trend_intelligence.features` only reads trailing
windows.  A target at origin ``t`` for horizon ``h`` is observable only once bar
``t+h`` has closed, so rows without a fully matured future are left NaN and are
never scored.

Target definitions
------------------
``score(t+h)``
    The same causal 0-100 score evaluated at ``t+h``.  This is the future state,
    not a re-derivation from the forecast: the score at ``t+h`` uses only bars
    ``<= t+h``.
``delta_score = score(t+h) - score(t)``
    Expected strength change.
``strength_event``
    ``strengthening`` when ``delta_score >= strength_change_threshold``,
    ``weakening`` when ``<= -threshold``, else ``stable``.
``direction(t+h)``
    ``BULL`` / ``BEAR`` / ``NEUTRAL`` at ``t+h``.
``continuation`` / ``reversal``
    Conditional on the origin having a non-neutral direction: 1 when the future
    direction equals / opposes it.  Undefined (NaN) for a ranging origin, because
    "continuation" has no meaning without a trend to continue.
``ranging_transition``
    ``direction(t+h) == NEUTRAL``.  Ranging is an explicit directional state, not
    the absence of a category.
``directional_efficiency(t, h)``
    ``|log(C_{t+h}/C_t)| / sum_{i=1..h} |log(C_{t+i}/C_{t+i-1})|`` in ``[0, 1]``.
    This is Kaufman's efficiency measured *forward*: 1 means the whole path went
    in one direction, 0 means it wandered and returned.
``displacement_atr(t, h)``
    ``(C_{t+h} - C_t) / (ATR_t * sqrt(h))``.  Dividing by ``sqrt(h)`` removes the
    mechanical growth of a random walk, so values are comparable across horizons.
``persistence(t, h)``
    Share of the next ``h`` bars whose score is at or above
    ``targets.persistence_threshold``.  A trend that is strong only at ``t`` and
    immediately decays scores low even if ``score(t+h)`` happens to be high.
``consistency(t, h)``
    Share of the next ``h`` returns whose sign agrees with the net move over the
    whole horizon.  Exact zero returns are excluded from the denominator.

All targets use the frozen category thresholds described in
:mod:`src.trend_intelligence.classification`; no target is computed with
information from outside its own future window except those thresholds, which
are fitted once before the first out-of-sample origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .classification import category_from_score
from .config import TrendSettings

DIRECTION_CLASSES: tuple[str, ...] = ("BEAR", "NEUTRAL", "BULL")
#: Classifier label order for the strength-change event.
STRENGTH_CLASSES: tuple[str, ...] = ("weakening", "stable", "strengthening")

DIRECTION_CODE: Dict[str, int] = {name: i for i, name in enumerate(DIRECTION_CLASSES)}
STRENGTH_CODE: Dict[str, int] = {name: i for i, name in enumerate(STRENGTH_CLASSES)}


def _log_returns(close: pd.Series) -> pd.Series:
    return np.log(close.astype("float64")).diff()


def future_value(series: pd.Series, horizon: int) -> pd.Series:
    """Value at ``t + horizon`` (NaN when the future bar does not exist)."""
    return series.shift(-int(horizon))


def future_directional_efficiency(close: pd.Series, horizon: int) -> pd.Series:
    """Forward Kaufman efficiency: net move / path length over the next h bars."""
    horizon = int(horizon)
    log_close = np.log(close.astype("float64").where(close > 0))
    r = _log_returns(close)
    path = r.abs().rolling(horizon, min_periods=horizon).sum().shift(-horizon)
    net = (log_close.shift(-horizon) - log_close).abs()
    out = net / path.where(path > 0)
    return out.clip(lower=0.0, upper=1.0).replace([np.inf, -np.inf], np.nan)


def future_displacement_atr(
    close: pd.Series, atr: pd.Series, horizon: int
) -> pd.Series:
    """Signed net displacement over h bars, in ATR units and scaled by sqrt(h)."""
    horizon = int(horizon)
    move = close.shift(-horizon) - close
    risk = atr * np.sqrt(float(horizon))
    out = move / risk.where(risk > 0)
    return out.replace([np.inf, -np.inf], np.nan)


def future_persistence(
    score: pd.Series, horizon: int, threshold: float
) -> pd.Series:
    """Share of the next h bars with ``score >= threshold``."""
    horizon = int(horizon)
    above = (score >= float(threshold)).astype("float64")
    above = above.where(score.notna())
    out = above.rolling(horizon, min_periods=horizon).mean().shift(-horizon)
    return out


def future_directional_consistency(close: pd.Series, horizon: int) -> pd.Series:
    """Share of next-h bar returns whose sign matches the net h-bar move."""
    horizon = int(horizon)
    rets = _log_returns(close)
    net = np.log(close.astype("float64").where(close > 0)).shift(-horizon) - np.log(
        close.astype("float64").where(close > 0)
    )
    net_sign = np.sign(net)
    matches: List[pd.Series] = []
    for step in range(1, horizon + 1):
        forward = rets.shift(-step)
        sign = np.sign(forward)
        match = (sign == net_sign) & (sign != 0)
        matches.append(match.astype("float64").where(forward.notna()))
    stacked = pd.concat(matches, axis=1)
    out = stacked.mean(axis=1, skipna=True)
    # Fewer than half the bars observed is not a usable consistency measure.
    observed = stacked.notna().sum(axis=1)
    out = out.where(observed >= max(1, horizon // 2))
    return out


def strength_event(delta_score: pd.Series, threshold: float) -> pd.Series:
    """Three-way strength change, aligned to :data:`STRENGTH_CLASSES`."""
    out = pd.Series("stable", index=delta_score.index, dtype="object")
    out.loc[delta_score >= float(threshold)] = "strengthening"
    out.loc[delta_score <= -float(threshold)] = "weakening"
    out.loc[delta_score.isna()] = None
    return out


def continuation_labels(
    current_direction: pd.Series, future_direction: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """``(continuation, reversal)`` in ``{0, 1, NaN}`` for non-neutral origins."""
    continuation = pd.Series(np.nan, index=current_direction.index, dtype="float64")
    reversal = pd.Series(np.nan, index=current_direction.index, dtype="float64")
    bull = current_direction == "BULL"
    bear = current_direction == "BEAR"
    continuation.loc[bull] = (future_direction.loc[bull] == "BULL").astype("float64")
    continuation.loc[bear] = (future_direction.loc[bear] == "BEAR").astype("float64")
    reversal.loc[bull] = (future_direction.loc[bull] == "BEAR").astype("float64")
    reversal.loc[bear] = (future_direction.loc[bear] == "BULL").astype("float64")
    continuation.loc[future_direction.isna()] = np.nan
    reversal.loc[future_direction.isna()] = np.nan
    return continuation, reversal


@dataclass
class HorizonTargets:
    """All targets for one horizon, indexed like the input frame."""

    horizon_label: str
    horizon_bars: int
    frame: pd.DataFrame

    def mature_mask(self) -> np.ndarray:
        needed = ["target_score", "target_direction", "target_category", "target_delta_score"]
        sub = self.frame.loc[:, needed]
        return np.isfinite(sub["target_score"].to_numpy(dtype="float64")) & sub[
            "target_direction"
        ].notna().to_numpy()


def build_targets_for_horizon(
    close: pd.Series,
    atr: pd.Series,
    state: pd.DataFrame,
    horizon: int,
    thresholds: Sequence[float],
    settings: TrendSettings,
) -> HorizonTargets:
    """Build every target for one horizon."""
    horizon = int(horizon)
    frame = pd.DataFrame(index=close.index)
    future_score = future_value(state["trend_score"], horizon)
    future_direction = future_value(state["trend_direction"], horizon)
    future_category = category_from_score(future_score, thresholds, settings.categories)

    frame["target_score"] = future_score
    frame["target_direction"] = future_direction
    frame["target_category"] = future_category
    frame["target_delta_score"] = future_score - state["trend_score"]
    frame["target_strength_event"] = strength_event(
        frame["target_delta_score"], float(settings.targets["strength_change_threshold"])
    )
    frame["target_material_change"] = (
        frame["target_delta_score"].abs()
        >= float(settings.targets["material_change_threshold"])
    ).where(frame["target_delta_score"].notna())

    continuation, reversal = continuation_labels(
        state["trend_direction"], future_direction
    )
    frame["target_continuation"] = continuation
    frame["target_reversal"] = reversal
    frame["target_ranging"] = (future_direction == "NEUTRAL").astype("float64").where(
        future_direction.notna()
    )

    frame["target_efficiency"] = future_directional_efficiency(close, horizon)
    frame["target_displacement_atr"] = future_displacement_atr(close, atr, horizon)
    frame["target_persistence"] = future_persistence(
        state["trend_score"], horizon, float(settings.targets["persistence_threshold"])
    )
    frame["target_consistency"] = future_directional_consistency(close, horizon)

    frame["target_direction_code"] = frame["target_direction"].map(DIRECTION_CODE)
    frame["target_strength_code"] = frame["target_strength_event"].map(STRENGTH_CODE)
    frame["mature"] = np.isfinite(frame["target_score"].to_numpy(dtype="float64"))
    return HorizonTargets(
        horizon_label=settings.horizon_for_bars(horizon).label,  # type: ignore[union-attr]
        horizon_bars=horizon,
        frame=frame,
    )


def build_target_frame(
    close: pd.Series,
    atr: pd.Series,
    state: pd.DataFrame,
    thresholds: Sequence[float],
    settings: TrendSettings,
) -> Dict[int, HorizonTargets]:
    """Targets for every configured horizon, keyed by bar count."""
    return {
        h.bars: build_targets_for_horizon(close, atr, state, h.bars, thresholds, settings)
        for h in settings.horizons
    }


def target_documentation(settings: TrendSettings) -> pd.DataFrame:
    """A table of target formulas and thresholds for the UI / report."""
    rows = [
        {
            "target": "future trend score",
            "definition": "score(t+h) from the same causal indicator set",
            "unit": "0-100 index",
            "threshold": "",
        },
        {
            "target": "strength category",
            "definition": "category(t+h) from the frozen training quantiles",
            "unit": "5 ordered classes",
            "threshold": ", ".join(f"{t:g}" for t in settings.classification["thresholds"]),
        },
        {
            "target": "strength event",
            "definition": "sign and size of score(t+h) - score(t)",
            "unit": "strengthening / stable / weakening",
            "threshold": f"|delta| >= {settings.targets['strength_change_threshold']:g} points",
        },
        {
            "target": "continuation / reversal",
            "definition": "future direction equals / opposes the origin direction",
            "unit": "binary, non-neutral origins only",
            "threshold": f"neutral band +/-{settings.score['neutral_band']:g} vote",
        },
        {
            "target": "ranging transition",
            "definition": "direction(t+h) == NEUTRAL",
            "unit": "binary",
            "threshold": f"neutral band +/-{settings.score['neutral_band']:g} vote",
        },
        {
            "target": "directional efficiency",
            "definition": "|net log move| / sum of |bar log returns| over t+1..t+h",
            "unit": "0-1",
            "threshold": "",
        },
        {
            "target": "displacement / ATR",
            "definition": "(C(t+h) - C(t)) / (ATR(t) * sqrt(h))",
            "unit": "ATR units",
            "threshold": "",
        },
        {
            "target": "trend persistence",
            "definition": "share of next h bars with score >= persistence threshold",
            "unit": "0-1",
            "threshold": f"score >= {settings.targets['persistence_threshold']:g}",
        },
        {
            "target": "directional consistency",
            "definition": "share of next h returns agreeing with the net h-bar sign",
            "unit": "0-1",
            "threshold": "",
        },
    ]
    return pd.DataFrame(rows)


def target_leakage_probe(
    close: pd.Series,
    atr: pd.Series,
    state: pd.DataFrame,
    horizon: int,
    thresholds: Sequence[float],
    settings: TrendSettings,
    *,
    cut: int,
) -> Dict[str, float]:
    """Recompute targets on a truncated future and compare the shared rows.

    A target at ``t`` may depend on bars up to ``t + h`` and no later.  Truncating
    the frame immediately after ``t + h`` must therefore leave that row bitwise
    unchanged.  The probe returns the maximum absolute difference over the shared
    index; a non-zero value means future information beyond the horizon leaked in.
    """
    horizon = int(horizon)
    full = build_targets_for_horizon(close, atr, state, horizon, thresholds, settings).frame
    cut = min(int(cut), len(close) - 1)
    truncated = build_targets_for_horizon(
        close.iloc[: cut + 1],
        atr.iloc[: cut + 1],
        state.iloc[: cut + 1],
        horizon,
        thresholds,
        settings,
    ).frame
    shared = full.index.intersection(truncated.index)
    # Only origins whose entire horizon lies inside the truncated frame can be
    # compared: for a later origin the "truncated" target is legitimately partial
    # (or missing), and comparing it would flag an artefact of the probe itself.
    last_complete = max(0, cut - horizon)
    shared = shared[shared <= close.index[last_complete]]
    if len(shared) == 0:
        return {"n_compared": 0.0, "max_abs_diff": float("nan")}
    a = full.loc[shared].select_dtypes(include=[np.number]).to_numpy(dtype="float64")
    b = truncated.loc[shared].select_dtypes(include=[np.number]).to_numpy(dtype="float64")
    diff = np.abs(a - b)
    finite = np.isfinite(diff)
    return {
        "n_compared": float(a.size),
        "max_abs_diff": float(np.nanmax(diff[finite])) if finite.any() else float("nan"),
    }
