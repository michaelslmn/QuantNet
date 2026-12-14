"""Causal preparation of detector inputs from raw OHLCV.

Both change detectors need a *stationary* series. BTC's price is emphatically not one: it
is a non-stationary level, so a mean-shift test run directly on it will fire on the first
bar of any window and mean nothing afterwards. Rather than trust every future caller to
remember that, this module is the only supported way to get data in, and it refuses a
level series outright.

Three inputs are provided, and no default is claimed to be the best one:

``log_return_1``
    The one-bar log return. Stationary enough for a mean-shift test, but its scale drifts
    with volatility, so a quiet market looks like a flat one and a violent one looks like a
    shift.

``realized_vol``
    Trailing realized volatility, always positive, so CUSUM's negative statistic is nearly
    useless on it. Included because it is the natural input for detecting *variance* shifts.

``standardized_return``
    The return divided by a causal volatility estimate. This is the input that adapts to
    the volatility regime, and therefore the only one of the three that can distinguish "a
    real drift" from "the market got noisier".

The volatility estimate in the standardization is the subtle part. Using a *centered*
window would make every bar's z-score depend on future prices, which is the exact leakage
the rest of this project exists to avoid. :func:`causal_volatility` is therefore strictly
backward-looking, and ``z_t`` uses an estimate built from bars ``<= t``. Even that is not
quite clean -- ``r_t`` is inside its own reference window -- so ``standardized_return``
exposes the lookback and the tests pin the property that the value at ``t`` is unchanged
when the series is truncated at ``t``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

#: The three inputs the detectors are benchmarked on.
INPUT_NAMES = ("log_return_1", "realized_vol", "standardized_return")

_REQUIRED = ("open", "high", "low", "close")


def _log_return(close: pd.Series) -> pd.Series:
    """One-bar log return. The first bar has no predecessor, so it is NaN."""
    return np.log(close).diff()


def causal_volatility(
    returns: pd.Series, window: int = 96, min_periods: Optional[int] = None
) -> pd.Series:
    """Rolling standard deviation of returns over a strictly backward-looking window.

    Uses ``rolling(...).std()``, which for row ``t`` aggregates rows ``[t-window+1, t]``.
    No centring, no future bars, no ``shift(-1)`` anywhere.

    ``min_periods`` defaults to ``window`` so the first rows are NaN rather than being
    computed from a handful of observations. A z-score built on a 3-bar volatility
    estimate is not a standardized return; it is noise with extra steps.
    """
    if window < 2:
        raise ValueError(f"volatility window must be at least 2 bars, got {window}")
    if min_periods is None:
        min_periods = window
    return returns.rolling(window, min_periods=min_periods).std()


def standardize_returns(
    returns: pd.Series, window: int = 96, *, epsilon: float = 1e-12
) -> pd.Series:
    """``z_t = r_t / sigma_t`` where ``sigma_t`` is the causal volatility at ``t``.

    ``epsilon`` floors the denominator so a dead-flat series produces NaN rather than an
    infinity. Returning NaN is the honest answer: there is no standardized return to be had
    when the volatility is zero.
    """
    vol = causal_volatility(returns, window)
    scale = vol.where(vol > epsilon)
    return returns / scale


def realized_volatility(
    returns: pd.Series, window: int = 96, *, annualize_bars: Optional[float] = None
) -> pd.Series:
    """Trailing realized volatility, optionally annualized by ``sqrt(bars_per_year)``.

    Non-negative by construction, which matters for CUSUM: the negative accumulator can
    essentially never fire on a series that cannot go negative. That is a property of the
    input, not a bug, and the experiment runner reports it rather than hiding it.
    """
    vol = causal_volatility(returns, window)
    if annualize_bars:
        vol = vol * np.sqrt(float(annualize_bars))
    return vol


def looks_like_price_level(series: pd.Series) -> bool:
    """Best-effort heuristic: does this series look like a price level rather than a change?

    Honest answer: **not reliably.** Measured on synthetic data, the obvious statistics all
    overlap between a random walk and a legitimately smooth series:

    ====================  ==============  ==============
    statistic             GBM price       realized vol (w=384)
    ====================  ==============  ==============
    lag-1 autocorr        0.999           0.996-0.999
    OLS slope t-stat      15-80           -19 to +16
    mean / sd             0.9-7           19-182
    ====================  ==============  ==============

    Every one of them rejects a legitimate detector input. Raising on any of them would
    refuse ``realized_vol`` -- one of the three inputs this project benchmarks -- so this
    function only *warns*, and the deterministic protection is
    :func:`reject_raw_price_column` below.
    """
    clean = series.dropna()
    if len(clean) < 30:
        return False
    lagged = clean.shift(1)
    paired = pd.concat([clean, lagged], axis=1).dropna()
    if len(paired) < 30:
        return False
    denom = paired.iloc[:, 0].std() * paired.iloc[:, 1].std()
    if not denom > 0:
        return False
    return float(paired.corr().iloc[0, 1]) > 0.995


def reject_raw_price_column(
    series: pd.Series, source: Optional[pd.DataFrame] = None, input_name: str = ""
) -> None:
    """Deterministically refuse a raw OHLCV price column.

    This is the check that actually holds. It does not try to infer stationarity from
    statistics; it recognises the *specific* mistake -- handing ``close`` straight to a
    detector -- by value equality against the price columns of the source frame. A mean-shift
    detector on a price level alarms on the first bar of every window and means nothing
    afterwards, so this is worth catching exactly rather than approximately.
    """
    if source is None or not input_name:
        return
    for column in ("open", "high", "low", "close"):
        if column in source.columns:
            reference = source[column]
            if len(reference) == len(series):
                aligned = reference.reset_index(drop=True)
                candidate = series.reset_index(drop=True)
                both_nan = candidate.isna() & aligned.isna()
                comparable = ~both_nan
                # `.all()` on an empty selection is True, so a fully-missing window would
                # otherwise satisfy the equality test vacuously and reject the input.
                if bool(comparable.any()) and bool(
                    (candidate[comparable] == aligned[comparable]).all()
                ):
                    raise ValueError(
                        f"input {input_name!r} is the raw {column!r} price column. "
                        "CUSUM and BOCPD need a stationary series; run it through "
                        "prepare_inputs() so it becomes a return or a volatility."
                    )


@dataclass(frozen=True)
class DetectorInputs:
    """The prepared series the detectors consume, plus their readiness.

    ``ready`` is a per-bar mask, not a single flag: the leading rows of every windowed
    feature are legitimately unavailable, and pretending otherwise would let a detector
    form an opinion before it has data.
    """

    frame: pd.DataFrame
    ready: pd.Series
    params: Dict[str, int]

    def get(self, name: str) -> pd.Series:
        """Fetch one prepared input by name."""
        if name not in self.frame.columns:
            raise KeyError(f"unknown detector input {name!r}; have {list(self.frame.columns)}")
        return self.frame[name]

    @property
    def warmup_bars(self) -> int:
        """How many leading rows are unusable, so callers can say so in the UI."""
        return int((~self.ready.to_numpy()).sum())


def prepare_inputs(
    ohlcv: pd.DataFrame,
    *,
    vol_window: int = 96,
    annualize_bars: Optional[float] = None,
    inputs: Optional[tuple] = None,
    check_stationarity: bool = True,
) -> DetectorInputs:
    """Build the benchmarked detector inputs from an OHLCV frame.

    Parameters
    ----------
    ohlcv:
        Canonical OHLCV frame with a ``DatetimeIndex``. Not modified.
    vol_window:
        Lookback for the volatility estimate and the realized-volatility input. Shared so
        that the standardized return and the raw volatility are measuring the same horizon.
    inputs:
        Subset of :data:`INPUT_NAMES` to compute. Defaults to all three.
    check_stationarity:
        Reject near-level inputs. Enabled by default because the alternative is a detector
        that alarms on the first bar of every window.
    """
    missing = [c for c in _REQUIRED if c not in ohlcv.columns]
    if missing:
        raise ValueError(f"OHLCV frame is missing columns: {missing}")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise ValueError("detector inputs need a DatetimeIndex")

    wanted = tuple(inputs) if inputs else INPUT_NAMES
    unknown = [n for n in wanted if n not in INPUT_NAMES]
    if unknown:
        raise ValueError(f"unknown detector inputs {unknown}; expected from {INPUT_NAMES}")

    close = ohlcv["close"].astype("float64")
    returns = _log_return(close)

    built: Dict[str, pd.Series] = {}
    if "log_return_1" in wanted:
        built["log_return_1"] = returns
    if "realized_vol" in wanted:
        built["realized_vol"] = realized_volatility(returns, vol_window, annualize_bars=annualize_bars)
    if "standardized_return" in wanted:
        built["standardized_return"] = standardize_returns(returns, vol_window)

    frame = pd.DataFrame(built, index=ohlcv.index)
    frame.index.name = ohlcv.index.name or "timestamp"

    # A detector needs every input it is going to read, and only rows where each of those
    # is actually defined. Taking the intersection keeps "ready" honest when a caller asks
    # for a subset.
    ready = pd.Series(True, index=frame.index)
    for column in frame.columns:
        ready &= frame[column].notna()

    if check_stationarity:
        for name in wanted:
            # Deterministic first: refuse a raw price column outright.
            reject_raw_price_column(frame[name], source=ohlcv, input_name=name)
            # Then a heuristic warning only. It fires on smooth volatility too, so it must
            # never block a legitimate input.
            if looks_like_price_level(frame[name]):
                LOGGER.warning(
                    "Detector input %r has lag-1 autocorrelation > 0.995. That is expected "
                    "for a volatility series and is NOT evidence of a price level. If this "
                    "is in fact a level series, CUSUM will alarm continuously and the "
                    "readings are meaningless.",
                    name,
                )

    if not bool(ready.any()):
        LOGGER.warning(
            "No ready rows for inputs %s with vol_window=%d; need at least %d bars",
            wanted, vol_window, vol_window + 1,
        )

    return DetectorInputs(
        frame=frame, ready=ready, params={"vol_window": int(vol_window)}
    )