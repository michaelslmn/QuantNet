"""A transparent reference regime, computed straight from raw OHLCV.

The point of this module is to give the HMM something to be *checked against* that was
not produced by the HMM. The alternative -- comparing the model's output to itself -- is
circular and proves nothing.

So everything here is computed from close/high/low alone, with rules you can read:

* **trend** is the return over a trailing window, judged against the *noise expected over
  that same window* -- a volatility-scaled signal-to-noise ratio. The line is drawn where
  the drift is as large as the noise that could have produced it by chance, so it adapts
  to whatever volatility the instrument is currently living in instead of hard-coding a
  number that only makes sense on one sample.
* **volatility** is trailing realized volatility, compared against its own trailing
  median on a *ratio*. A ratio needs the two to actually differ; a percentile rank does
  not, and ranking a near-constant series manufactures a spread out of nothing.
* Low volatility is applied last, so a quiet tape is called quiet even if the drift
  inside it happens to be positive. A calm drift is a calm drift.

Every quantity is strictly causal: the label stamped on bar ``t`` uses bars up to and
including ``t``, and nothing after it. Nothing here is smoothed or centred, and no
future value participates in any threshold. That matters -- a reference label built with
a centred window would be a better-looking lie.

Nothing in this module predicts anything. It labels what already happened so the
classifier's opinion can be compared with the tape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

#: Canonical keys, chosen to line up with the HMM's ``regime_key`` vocabulary.
KEYS: Tuple[str, ...] = ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL")

LABELS: Dict[str, str] = {
    "BULL": "Bull Trend",
    "BEAR": "Bear Trend",
    "SIDEWAYS": "Sideways / Range",
    "LOW_VOL": "Low Volatility",
}

_OHLCV = ["open", "high", "low", "close", "volume"]

#: Bars per year at each interval, for annualizing volatility. Only used for reporting.
BARS_PER_YEAR: Dict[str, int] = {
    "1m": 525_600, "3m": 175_200, "5m": 105_120, "15m": 35_040, "30m": 17_520,
    "1h": 8_760, "2h": 4_380, "4h": 2_190, "6h": 1_460, "8h": 1_095, "12h": 730,
    "1d": 365,
}


@dataclass(frozen=True)
class ReferenceParams:
    """Every knob the reference labeler has, in one inspectable place."""

    #: Bars used to measure direction, and the window for the realized-vol estimate.
    trend_bars: int = 96
    #: Bars of trailing history the volatility baseline is measured over. Defaults to
    #: ``vol_baseline_window``.
    window: Optional[int] = None
    #: Baseline window for the volatility comparison. Kept deliberately long: a baseline
    #: that adapts within one window makes "calm" a momentary state, because once calm
    #: *is* the baseline the tape is no longer relatively quiet. A regime label that
    #: disappears while the regime is still in force is no use for comparison.
    vol_baseline_window: int = 2688
    #: A bar is "low volatility" when its realized vol is below this share of the trailing
    #: median vol. A ratio, deliberately: it only fires on a genuine relative quiet.
    low_vol_ratio: float = 0.70
    #: Drift must be at least this many times the noise expected over the window to count
    #: as a trend. Under a random walk this ratio is roughly ~N(0,1), so 1.0 fires on
    #: ~28% of bars and much of that is luck rather than trend; 1.5 takes roughly the
    #: most decisive 11% of bars on BTC futures. Any threshold has a false-positive rate,
    #: so this is a judgement call, and it is exposed in the UI for exactly that reason.
    trend_snr: float = 1.5
    #: Realized vol must exceed this fraction of price to be trusted as a noise scale.
    #: Without it, a perfectly smooth series (where vol is pure float error) reports a
    #: signal-to-noise ratio in the trillions and gets called a bull trend.
    vol_floor: float = 1e-9
    #: Bars per year, for annualizing the reported volatility.
    bars_per_year: int = 35_040

    @property
    def baseline_window(self) -> int:
        """The trailing window the volatility baseline is actually taken over."""
        return int(self.window or self.vol_baseline_window)

    def describe(self) -> str:
        return (
            f"trend over {self.trend_bars} bars, called a trend when drift exceeds "
            f"{self.trend_snr:g}x the volatility-scaled noise; low volatility below "
            f"{self.low_vol_ratio:.0%} of trailing median vol over "
            f"{self.baseline_window} bars"
        )


def _require_ohlcv(ohlcv: pd.DataFrame) -> None:
    missing = [c for c in _OHLCV if c not in ohlcv.columns]
    if missing:
        raise ValueError(f"Reference regimes need OHLCV columns; missing: {missing}")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise ValueError("Reference regimes need a DatetimeIndex")


def reference_regimes(
    ohlcv: pd.DataFrame,
    params: Optional[ReferenceParams] = None,
) -> pd.DataFrame:
    """Label every bar with a transparent, causal reference regime.

    Returns a frame indexed like ``ohlcv`` with ``ref_key``, ``ref_label`` and the
    ingredients that produced them, so a disagreement with the HMM can be explained
    rather than merely counted.
    """
    p = params or ReferenceParams()
    _require_ohlcv(ohlcv)
    needed = max(10, p.trend_bars, p.baseline_window)
    if len(ohlcv) < needed:
        raise ValueError(
            f"Need at least {needed} bars to build reference regimes "
            f"(a full {p.baseline_window}-bar volatility baseline), got {len(ohlcv)}"
        )

    close = ohlcv["close"].astype(float)
    returns = close.pct_change()
    trend = close.pct_change(p.trend_bars)

    vol = returns.rolling(p.trend_bars, min_periods=max(2, p.trend_bars // 4)).std()

    baseline_window = p.baseline_window
    # A partial baseline is not a baseline: asking for only an eighth of the window would
    # let the "quiet" call depend on a handful of bars.
    min_periods = baseline_window
    # Noise expected over the trend window: for a random walk of this volatility, a
    # trend_bars-long move of this size is unremarkable.
    noise = vol * np.sqrt(p.trend_bars)
    vol_baseline = vol.rolling(baseline_window, min_periods=min_periods).median()

    out = pd.DataFrame(index=ohlcv.index)
    out["close"] = close
    out["ref_trend_return"] = trend
    out["ref_trend_noise"] = noise
    out["ref_trend_snr"] = trend / noise.replace(0.0, np.nan)
    out["ref_volatility"] = vol
    out["ref_volatility_ratio"] = vol / vol_baseline.replace(0.0, np.nan)

    # Warm-up bars have no baseline yet, so they stay SIDEWAYS rather than being guessed.
    # The vol floor is relative to price so it means the same thing for BTC and for a
    # low-priced alt: vol that small is float error, not a market.
    floor = close.abs() * p.vol_floor
    ready = (
        noise.notna()
        & (vol > floor)
        & vol_baseline.notna()
        & (vol_baseline > floor)
    )

    # Strict inequality, so a trend has to *clear* the noise rather than tie it. A bar
    # whose drift exactly equals the noise is no more a trend than it is a coincidence.
    key = pd.Series("SIDEWAYS", index=ohlcv.index, dtype=object)
    bull = ready & (trend > p.trend_snr * noise)
    bear = ready & (trend < -p.trend_snr * noise)
    key[bull] = "BULL"
    key[bear] = "BEAR"
    # Volatility is applied last on purpose: a quiet tape is called quiet whatever its
    # drift, and a violent one is never mistaken for a calm trend.
    low_vol = ready & (out["ref_volatility_ratio"] < p.low_vol_ratio)
    key[low_vol] = "LOW_VOL"

    out["ref_key"] = key
    out["ref_label"] = key.map(LABELS)
    out["ref_ready"] = ready
    out["ref_annualized_vol"] = vol * np.sqrt(p.bars_per_year)
    return out


def forward_returns(
    ohlcv: pd.DataFrame, horizons: Sequence[int]
) -> pd.DataFrame:
    """Forward close-to-close return over each horizon, strictly into the future.

    The last ``max(horizons)`` bars are ``NaN`` because their future does not exist yet.
    """
    close = ohlcv["close"].astype(float)
    out = pd.DataFrame(index=ohlcv.index)
    for h in horizons:
        out[f"fwd_{h}"] = close.shift(-h) / close - 1.0
    return out


def _ready_subset(reference: pd.DataFrame) -> pd.DataFrame:
    """Drop warm-up bars when the frame carries a readiness flag.

    Warm-up bars are labelled ``SIDEWAYS`` as a placeholder rather than a judgement, so
    scoring them would measure the placeholder, not the reference. Frames built by hand
    for tests have no flag, and are taken as-is.
    """
    if "ref_ready" not in reference.columns:
        return reference
    ready = reference[reference["ref_ready"].fillna(False).astype(bool)]
    return ready if not ready.empty else reference


def compare(
    hmm: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    hmm_key: str = "regime_key",
) -> Dict[str, object]:
    """Score the HMM against the reference on their shared timestamps.

    Raw agreement is reported alongside Cohen's kappa. Agreement alone is misleading
    when both classifiers pile most bars into one regime, because a lazy classifier that
    always says ``SIDEWAYS`` scores well whenever ``SIDEWAYS`` is common. Kappa corrects
    for exactly that, and can be zero or negative for no better than chance agreement.

    Bars the reference has not warmed up on are excluded; see :func:`_ready_subset`.
    """
    if hmm_key not in hmm.columns:
        raise ValueError(f"HMM frame has no {hmm_key!r} column")

    reference = _ready_subset(reference)
    left = pd.DataFrame(index=pd.DatetimeIndex(pd.to_datetime(hmm["timestamp"], utc=True)))
    left["hmm"] = hmm[hmm_key].to_numpy()
    right = pd.DataFrame(index=pd.DatetimeIndex(reference.index))
    right["ref"] = reference["ref_key"].to_numpy()

    common = left.index.intersection(right.index)
    if len(common) == 0:
        raise ValueError("HMM predictions and reference regimes share no timestamps")
    left, right = left.loc[common], right.loc[common]

    a, b = left["hmm"].to_numpy(), right["ref"].to_numpy()
    matched = a == b
    n = len(a)

    counts: Dict[str, Dict[str, int]] = {h: {r: 0 for r in KEYS} for h in KEYS}
    for h, r in zip(a, b):
        counts.setdefault(h, {r: 0 for r in KEYS})[r] += 1

    observed = float(matched.mean()) if n else float("nan")
    # Chance agreement is the diagonal only: the probability both classifiers pick the
    # *same* regime if they were independent. Summing every confusion cell would give
    # 1.0 by construction and make kappa undefined.
    expected = 0.0
    for k in KEYS:
        expected += float((a == k).mean()) * float((b == k).mean()) if n else 0.0
    kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else float("nan")

    per_hmm = {
        h: {
            "n": int((a == h).sum()),
            "agreed": int(((a == h) & matched).sum()),
            "share": float((a == h).mean()) if n else 0.0,
        }
        for h in KEYS
    }
    per_hmm = {h: {**v, "agreement": (v["agreed"] / v["n"]) if v["n"] else float("nan")}
               for h, v in per_hmm.items()}

    # Where the two disagree, which one says what.
    pairs = (
        pd.DataFrame({"hmm": a, "ref": b})
        .groupby(["hmm", "ref"]).size()
        .sort_values(ascending=False)
    )

    return {
        "n_compared": n,
        "agreement": observed,
        "kappa": float(kappa),
        "expected_by_chance": expected,
        "confusion": counts,
        "per_hmm_regime": per_hmm,
        "top_disagreements": [
            {"hmm": str(idx[0]), "ref": str(idx[1]), "n": int(v)}
            for idx, v in pairs.items()
        ],
        "hmm_counts": {k: int((a == k).sum()) for k in KEYS},
        "ref_counts": {k: int((b == k).sum()) for k in KEYS},
    }


def outcome_table(
    hmm: pd.DataFrame,
    reference: pd.DataFrame,
    ohlcv: pd.DataFrame,
    horizons: Sequence[int] = (4, 12, 36, 96),
    *,
    hmm_key: str = "regime_key",
) -> pd.DataFrame:
    """What the tape actually did next, grouped by each classifier's own opinion.

    This is the part that keeps the exercise honest. A label is only worth having if the
    following bars behave differently from bars carrying another label; if the forward
    returns are indistinguishable, the regimes are decoration. Both groupings are shown
    so the HMM cannot be graded on the reference's homework.

    Each row also carries a Welch t-statistic for that regime's mean forward return
    against every other bar. A mean on its own invites over-reading: with tens of
    thousands of bars, a 0.1% edge will look impressive in a table and mean nothing.
    A tiny ``t`` is the signal that a label is not actually separating the future.
    """
    rows: List[Dict[str, object]] = []
    index = pd.DatetimeIndex(pd.to_datetime(hmm["timestamp"], utc=True))
    hmm_side = pd.DataFrame({"key": hmm[hmm_key].to_numpy()}, index=index)
    ref_side = pd.DataFrame({"key": reference["ref_key"].to_numpy()}, index=reference.index)
    fwd = forward_returns(ohlcv, horizons)

    for source, frame in (("hmm", hmm_side), ("reference", ref_side)):
        frame_idx = frame.index
        for key in KEYS:
            mask = (frame["key"] == key).reindex(frame_idx).fillna(False)
            if not mask.any():
                continue
            row: Dict[str, object] = {"source": source, "regime": key,
                                      "label": LABELS[key], "n": int(mask.sum())}
            for h in horizons:
                col = f"fwd_{h}"
                series = fwd[col].reindex(frame_idx)[mask].dropna()
                if len(series):
                    row[f"mean_{col}"] = float(series.mean())
                    row[f"std_{col}"] = float(series.std(ddof=0))
                    row[f"n_{col}"] = int(len(series))
                    row[f"pos_{col}"] = float((series > 0).mean())
                    row[f"t_{col}"] = _welch_t(series, fwd[col].reindex(frame_idx)[~mask].dropna())
                else:
                    for suffix in ("mean", "std", "n", "pos", "t"):
                        row[f"{suffix}_{col}"] = 0 if suffix == "n" else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def _welch_t(a: pd.Series, b: pd.Series) -> float:
    """Welch's t for the mean of ``a`` against ``b``, or NaN if it is not defined.

    NaN is the honest answer for a one-sided comparison (nothing to compare against) or
    for a degenerate spread, and is preferable to coercing either to zero.
    """
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    se_sq = va / len(a) + vb / len(b)
    if not se_sq > 0:
        return float("nan")
    return float((a.mean() - b.mean()) / np.sqrt(se_sq))
