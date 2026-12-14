"""Causal targets and timestamp validation for volatility forecasting.

Definitions (all documented in the UI and in experiment metadata)
-----------------------------------------------------------------
``r_t = log(close_t / close_{t-1})``
    One-bar log return.  Row ``t`` is the candle that closed at ``t`` and is
    therefore known at ``t``.

``RV(t, h) = sum_{i=1..h} r_{t+i}^2``
    Future realised variance over the next ``h`` bars.  The forecast origin is
    ``t``; the target is only *observable* once bar ``t+h`` has closed.  A target
    with ``t+h > n-1`` is **immature** and is never returned as a number -- it is
    NaN with a separate maturity mask, which is what prevents a walk-forward run
    from scoring a partially observed horizon.

``RV_bar(t, h) = RV(t, h) / h``
    Mean per-bar variance over the horizon.  Models fit this scale so that all
    horizons share one unit; a forecast is multiplied by ``h`` to produce the
    cumulative quantity above.  This is the distinction the brief asks for:
    a one-step conditional variance is not a horizon variance.

No function here fills, interpolates, or back-fills a return.  Missing candles
remain missing; :func:`validate_spacing` reports them and refuses a series whose
gap is too large for the configured horizon semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


class SpacingError(ValueError):
    """Raised when the timestamp grid cannot support the configured horizon semantics."""

    def __init__(self, message: str, report: "SpacingReport") -> None:
        super().__init__(message)
        self.report = report


@dataclass
class SpacingReport:
    expected_minutes: float
    n_bars: int
    n_gaps: int
    n_missing_bars: int
    max_gap_minutes: float
    max_gap_bars: float
    first_gap_at: Optional[str]
    ok: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expected_minutes": self.expected_minutes,
            "n_bars": self.n_bars,
            "n_gaps": self.n_gaps,
            "n_missing_bars": self.n_missing_bars,
            "max_gap_minutes": self.max_gap_minutes,
            "max_gap_bars": self.max_gap_bars,
            "first_gap_at": self.first_gap_at,
            "ok": bool(self.ok),
        }


# --------------------------------------------------------------------------------------
# Timestamp validation
# --------------------------------------------------------------------------------------
def validate_spacing(
    index: pd.DatetimeIndex,
    *,
    expected_minutes: float = 15.0,
    max_gap_bars: int = 4,
    require_regular: bool = True,
) -> SpacingReport:
    """Check that consecutive candles are on the expected grid.

    A gap of ``g`` minutes is ``g / expected_minutes`` bars wide.  Gaps up to
    ``max_gap_bars`` are *reported* and tolerated: the target is then a sum over
    the next ``h`` **observed** bars, which may span slightly more than ``h``
    wall-clock hours.  Larger gaps make an "h-bar" horizon ambiguous, so the
    run is refused unless ``require_regular=False``.

    Returns a report; raises :class:`SpacingError` when the report is not ``ok``
    and ``require_regular`` is true.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"OHLCV index must be a DatetimeIndex, got {type(index).__name__}")
    if index.empty:
        raise ValueError("cannot validate an empty OHLCV index")
    if not index.is_monotonic_increasing:
        raise ValueError("OHLCV index must be sorted ascending")
    if index.has_duplicates:
        raise ValueError("OHLCV index contains duplicate timestamps")

    expected_minutes = float(expected_minutes)
    if expected_minutes <= 0:
        raise ValueError(f"expected_minutes must be > 0, got {expected_minutes}")
    if len(index) < 2:
        report = SpacingReport(
            expected_minutes=expected_minutes,
            n_bars=len(index),
            n_gaps=0,
            n_missing_bars=0,
            max_gap_minutes=0.0,
            max_gap_bars=0.0,
            first_gap_at=None,
            ok=True,
        )
        return report

    deltas = np.diff(index.as_unit("ns").asi8).astype("float64") / 60_000_000_000.0  # ns -> minutes
    expected = expected_minutes
    bad = ~np.isclose(deltas, expected, rtol=0.0, atol=1e-9)
    n_gaps = int(bad.sum())
    # Missing bars in a gap: a 45-minute step on a 15-minute grid skips 2 bars.
    missing = np.maximum(0.0, np.round(deltas / expected) - 1.0)
    gap_minutes_max = float(deltas.max()) if deltas.size else 0.0
    # Width of the largest step, expressed in bars.  A regular 15m grid gives 1.0;
    # a 15m + 60m gap gives 5.0.
    gap_bars_max = gap_minutes_max / expected
    first_gap_at = str(index[int(np.argmax(bad))]) if n_gaps else None
    ok = bool(gap_bars_max <= float(max_gap_bars))
    report = SpacingReport(
        expected_minutes=expected,
        n_bars=len(index),
        n_gaps=n_gaps,
        n_missing_bars=int(missing.sum()),
        max_gap_minutes=gap_minutes_max,
        max_gap_bars=gap_bars_max,
        first_gap_at=first_gap_at,
        ok=ok,
    )
    if require_regular and not ok:
        raise SpacingError(
            f"OHLCV timestamps are not on a usable {expected:g}-minute grid: the largest "
            f"step is {gap_minutes_max:.0f} minutes ({gap_bars_max:.2f} bars) at "
            f"{first_gap_at}, above the configured tolerance of {max_gap_bars} bars. "
            "Horizons are defined in bars, so a larger gap makes an h-bar target "
            "ambiguous. Repair the candles or raise volatility_forecast.data.max_gap_bars.",
            report,
        )
    return report


# --------------------------------------------------------------------------------------
# Returns and targets
# --------------------------------------------------------------------------------------
def log_returns(close: pd.Series) -> pd.Series:
    """``r_t = log(close_t / close_{t-1})``; the first bar is NaN."""
    values = pd.to_numeric(close, errors="coerce").astype("float64")
    out = np.log(values).diff()
    out.name = "log_return"
    return out


def squared_returns(returns: pd.Series) -> pd.Series:
    out = returns.astype("float64") ** 2
    out.name = "squared_return"
    return out


def future_realized_variance(returns: pd.Series, horizon: int) -> pd.Series:
    """``RV(t, h) = sum_{i=1..h} r_{t+i}^2`` with immature rows set to NaN.

    Implemented as a trailing window sum shifted back by ``h`` bars.  The shift is
    what makes the target forward-looking; the sum itself only reads the ``h``
    returns inside the window.  A reverse cumulative sum would be O(n) too, but its
    subtraction lets bars *after* ``t+h`` perturb the last bits of a matured value
    through cancellation.  The windowed sum keeps a matured target bitwise
    independent of later data, which is the property the leakage tests assert.

    Rows ``t > n-1-h`` are NaN by construction -- that is the maturity guarantee.
    """
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1 bar, got {horizon}")
    r2 = squared_returns(returns).astype("float64")
    # rolling(j) sums r2[j-h+1 .. j]; shift(-h) moves that sum back to origin j-h,
    # i.e. origin t receives r2[t+1 .. t+h].  ``min_periods=horizon`` refuses a
    # window containing a missing return instead of silently summing fewer bars.
    out = r2.rolling(horizon, min_periods=horizon).sum().shift(-horizon)
    out = out.where(np.isfinite(out) & (out >= 0.0))
    out.name = f"rv_{horizon}"
    return out


def future_mean_variance(returns: pd.Series, horizon: int) -> pd.Series:
    """Per-bar variance over the horizon: ``RV(t, h) / h``."""
    out = future_realized_variance(returns, horizon) / float(horizon)
    out.name = f"rv_bar_{int(horizon)}"
    return out


def maturity_mask(n_rows: int, horizon: int) -> np.ndarray:
    """Boolean mask of origins whose ``horizon`` has fully matured inside the sample."""
    horizon = int(horizon)
    mask = np.zeros(int(n_rows), dtype=bool)
    if n_rows > horizon:
        mask[: n_rows - horizon] = True
    return mask


def trailing_variance(returns: pd.Series, window: int) -> pd.Series:
    """Trailing mean squared return over ``window`` bars (causal, right-aligned)."""
    window = int(window)
    if window < 2:
        raise ValueError(f"window must be >= 2 bars, got {window}")
    out = squared_returns(returns).rolling(window, min_periods=window).mean()
    out.name = f"trailing_var_{window}"
    return out


def trailing_volatility(returns: pd.Series, window: int) -> pd.Series:
    out = np.sqrt(trailing_variance(returns, window))
    out.name = f"trailing_vol_{window}"
    return out


def annualize_volatility(volatility: pd.Series, bars_per_year: float) -> pd.Series:
    """Annualise a *per-bar* volatility: ``vol * sqrt(bars_per_year)``."""
    out = volatility * np.sqrt(float(bars_per_year))
    out.name = f"{volatility.name}_annualized"
    return out


def horizon_volatility(variance: pd.Series, horizon: int) -> pd.Series:
    """h-bar volatility from cumulative variance: ``sqrt(RV_h)`` (fraction, not %)."""
    out = np.sqrt(variance.clip(lower=0.0))
    out.name = f"vol_{int(horizon)}"
    return out


def realized_volatility_annualized(
    variance: pd.Series, horizon: int, bars_per_year: float
) -> pd.Series:
    """Annualised volatility from a cumulative h-bar variance."""
    out = np.sqrt(variance.clip(lower=0.0) / float(horizon) * float(bars_per_year))
    out.name = f"vol_{int(horizon)}_annualized"
    return out


def build_targets(returns: pd.Series, horizons: Sequence[int]) -> pd.DataFrame:
    """One column per horizon, all causal-by-construction (future sums, NaN when immature)."""
    frame = pd.DataFrame(index=returns.index)
    for h in horizons:
        frame[f"rv_{int(h)}"] = future_realized_variance(returns, int(h))
    return frame


def validate_returns(returns: pd.Series) -> Dict[str, Any]:
    """Report non-finite / zero / extreme returns instead of silently dropping them."""
    values = returns.to_numpy(dtype="float64")
    finite = np.isfinite(values)
    zeros = int(np.sum(finite & (values == 0.0)))
    return {
        "n_rows": int(values.size),
        "n_nonfinite": int((~finite).sum()),
        "n_zero": zeros,
        "min": float(np.nanmin(values)) if finite.any() else None,
        "max": float(np.nanmax(values)) if finite.any() else None,
    }


# --------------------------------------------------------------------------------------
# Realized volatility estimators (causal when used as trailing features; forward when
# used as targets via the same forward-sum construction). All are in variance units
# (fraction^2) unless named volatility.
# --------------------------------------------------------------------------------------
def _safe_log_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    n = pd.to_numeric(num, errors="coerce").astype("float64")
    d = pd.to_numeric(den, errors="coerce").astype("float64")
    valid = (n > 0) & (d > 0) & np.isfinite(n) & np.isfinite(d)
    out = pd.Series(np.nan, index=num.index, dtype="float64")
    out.loc[valid] = np.log(n.loc[valid] / d.loc[valid])
    return out


def parkinson_variance(high: pd.Series, low: pd.Series) -> pd.Series:
    """Parkinson per-bar variance proxy: (ln(H/L)^2) / (4 ln 2)."""
    hl = _safe_log_ratio(high, low)
    out = (hl ** 2) / (4.0 * np.log(2.0))
    out.name = "parkinson_var"
    return out


def garman_klass_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """Garman-Klass per-bar variance proxy (drift-independent)."""
    hl = _safe_log_ratio(high, low)
    co = _safe_log_ratio(close, open_)
    out = 0.5 * (hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (co ** 2)
    out.name = "garman_klass_var"
    return out.where(np.isfinite(out))


def rogers_satchell_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """Rogers-Satchell per-bar variance proxy (drift-robust)."""
    u = _safe_log_ratio(high, close) * _safe_log_ratio(high, open_)
    d = _safe_log_ratio(low, close) * _safe_log_ratio(low, open_)
    out = u + d
    out.name = "rogers_satchell_var"
    return out.where(np.isfinite(out))


def bipower_variance(returns: pd.Series) -> pd.Series:
    """Bar-to-bar bipower variation proxy: (pi/2)*|r_t||r_{t-1}|."""
    r = pd.to_numeric(returns, errors="coerce").astype("float64")
    out = (np.pi / 2.0) * r.abs() * r.shift(1).abs()
    out.name = "bipower_var"
    return out


def realized_quarticity(returns: pd.Series, window: int) -> pd.Series:
    """Trailing realized quarticity proxy: mean(r^4)*window (causal)."""
    r = pd.to_numeric(returns, errors="coerce").astype("float64")
    rq = (r ** 4).rolling(int(window), min_periods=int(window)).mean() * float(window)
    rq.name = f"rq_{int(window)}"
    return rq


def forward_sum(series: pd.Series, horizon: int) -> pd.Series:
    """Forward sum of next h observed values; immature rows NaN. Causal target only."""
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1 bar, got {horizon}")
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    out = values.rolling(horizon, min_periods=horizon).sum().shift(-horizon)
    out = out.where(np.isfinite(out))
    out.name = f"fwd_sum_{horizon}"
    return out


def forward_realized_variance_estimator(
    estimator_series: pd.Series, horizon: int, *, floor: float = 0.0
) -> pd.Series:
    """Forward h-bar realized variance from a per-bar estimator series."""
    out = forward_sum(estimator_series, horizon)
    if floor is not None:
        out = out.where(out >= float(floor))
    out.name = f"rv_est_{int(horizon)}"
    return out


def build_realized_estimator_frame(
    ohlcv: pd.DataFrame, returns: pd.Series, settings: Any = None
) -> pd.DataFrame:
    """Per-bar realized estimator proxies, all causal/past-only by row."""
    frame = pd.DataFrame(index=ohlcv.index)
    frame["rv_close"] = squared_returns(returns)
    frame["rv_bipower"] = bipower_variance(returns)
    if {"high", "low"}.issubset(ohlcv.columns):
        frame["rv_parkinson"] = parkinson_variance(ohlcv["high"], ohlcv["low"])
    if {"open", "high", "low", "close"}.issubset(ohlcv.columns):
        frame["rv_garman_klass"] = garman_klass_variance(
            ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"]
        )
        frame["rv_rogers_satchell"] = rogers_satchell_variance(
            ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"]
        )
    for col in frame.columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    return frame


def forward_direction_label(
    close: pd.Series, horizon: int, neutral_band_bps: float = 5.0
) -> pd.Series:
    """Causal target label from future close move; NaN when immature."""
    c = pd.to_numeric(close, errors="coerce").astype("float64")
    fwd = (c.shift(-int(horizon)) / c) - 1.0
    band = float(neutral_band_bps) / 10000.0
    out = pd.Series(np.nan, index=close.index, dtype="object")
    mature = fwd.notna() & (c > 0)
    out.loc[mature & (fwd > band)] = "UP"
    out.loc[mature & (fwd < -band)] = "DOWN"
    out.loc[mature & (fwd.abs() <= band)] = "FLAT"
    out.name = f"dir_{int(horizon)}"
    return out


def forward_spike_label(
    realized_variance: pd.Series, threshold: float
) -> pd.Series:
    """Binary spike label from matured realized variance and a causal threshold."""
    rv = pd.to_numeric(realized_variance, errors="coerce").astype("float64")
    out = pd.Series(np.nan, index=realized_variance.index, dtype="float64")
    mature = rv.notna() & np.isfinite(rv)
    out.loc[mature] = (rv.loc[mature] >= float(threshold)).astype(float)
    out.name = "spike"
    return out


def forward_contraction_label(
    realized_variance: pd.Series, threshold: float
) -> pd.Series:
    """Binary contraction label from matured realized variance and causal threshold."""
    rv = pd.to_numeric(realized_variance, errors="coerce").astype("float64")
    out = pd.Series(np.nan, index=realized_variance.index, dtype="float64")
    mature = rv.notna() & np.isfinite(rv)
    out.loc[mature] = (rv.loc[mature] <= float(threshold)).astype(float)
    out.name = "contraction"
    return out


def regime_class_from_quantiles(
    value: float, thresholds: Sequence[float], labels: Sequence[str]
) -> str:
    if not np.isfinite(value):
        return "UNKNOWN"
    for threshold, label in zip(thresholds, labels[:-1]):
        if value <= float(threshold):
            return str(label)
    return str(labels[-1])
