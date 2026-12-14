"""Causal feature matrix for expected-return forecasting.

Every column is a function of bars at or before its own row.  Rolling windows
are right-aligned, lags are positive shifts, and the only forward-looking code
in this package lives in ``targets.py``.  The HMM columns come from the
**filtered** posterior (forward filter only); the smoother is never used.

Feature groups
--------------
``momentum``
    Past returns, momentum acceleration, RSI, MACD.
``trend``
    EMA distance/slope, ADX and directional movement, ATR context.
``volatility``
    Realised-volatility ladders, percentile, downside volatility, HAR ratios.
``regime``
    Filtered HMM posterior probabilities, state age/entropy, and a causal
    BULL/BEAR/SIDEWAYS market-regime label derived from EMA and ADX.
``volume``
    Volume change, z-score, OBV slope, return-volume correlation.
``time``
    Clock features (sin/cos) and session dummies.  These are known in advance.
``structure``
    Reserved for market-structure features.  No ICT feature exists elsewhere in
    QuantNet, so this group is empty rather than fabricating values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .config import FEATURE_GROUPS, ExpectedReturnSettings

GROUP_PREFIXES: Dict[str, Tuple[str, ...]] = {
    "momentum": (
        "ret_",
        "momentum_",
        "rsi_",
        "macd",
    ),
    "trend": (
        "ema_",
        "adx",
        "plus_di",
        "minus_di",
        "di_",
        "atr_",
        "price_vs_",
    ),
    "volatility": (
        "rv_",
        "vol_",
        "downside_",
        "har_",
    ),
    "regime": (
        "hmm_",
        "market_",
    ),
    "volume": (
        "volume_",
        "obv_",
        "return_volume_",
    ),
    "time": (
        "hour_",
        "dow_",
        "session_",
    ),
    "structure": (
        "structure_",
        "swing_",
        "bos_",
        "mss_",
        "fvg_",
        "order_block_",
        "liquidity_",
        "premium_",
    ),
}


@dataclass
class FeatureBundle:
    frame: pd.DataFrame
    columns: List[str]
    groups: Dict[str, List[str]] = field(default_factory=dict)
    market_regime: pd.Series = field(default_factory=pd.Series)
    vol_regime: pd.Series = field(default_factory=pd.Series)
    rv_per_bar: pd.Series = field(default_factory=pd.Series)
    regimes_available: bool = False

    def select(self, groups: Optional[Iterable[str]] = None) -> List[str]:
        if groups is None:
            return list(self.columns)
        wanted = [g for g in groups if g in self.groups]
        return [c for g in wanted for c in self.groups[g]]


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    out = numerator / denominator.where(denominator != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = _safe_div(avg_gain, avg_loss)
    return 100.0 - 100.0 / (1.0 + rs)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )
    atr = _atr(high, low, close, period)
    plus_di = 100.0 * _safe_div(
        plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean(), atr
    )
    minus_di = 100.0 * _safe_div(
        minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean(), atr
    )
    dx = 100.0 * _safe_div((plus_di - minus_di).abs(), plus_di + minus_di)
    adx = dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return adx, plus_di, minus_di


def _session_labels(index: pd.DatetimeIndex) -> pd.Series:
    """UTC trading session; purely a clock feature, never price information."""
    hour = index.hour
    session = np.select(
        [
            (hour >= 0) & (hour < 8),
            (hour >= 8) & (hour < 13),
            (hour >= 13) & (hour < 21),
        ],
        ["asia", "london", "new_york"],
        default="off_hours",
    )
    return pd.Series(session, index=index, dtype="object")


def _group_of(column: str) -> str:
    for group in FEATURE_GROUPS:
        if any(column == prefix or column.startswith(prefix) for prefix in GROUP_PREFIXES[group]):
            return group
    return "other"


def build_feature_matrix(
    ohlcv: pd.DataFrame,
    settings: ExpectedReturnSettings,
    *,
    regime: Any = None,
) -> FeatureBundle:
    """Build every causal feature and tag each column with its group."""
    if ohlcv is None or ohlcv.empty:
        raise ValueError("build_feature_matrix requires a non-empty OHLCV frame")
    for column in ("open", "high", "low", "close", "volume"):
        if column not in ohlcv.columns:
            raise KeyError(f"build_feature_matrix requires column {column!r}")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise TypeError("OHLCV index must be a DatetimeIndex")

    cfg = settings.features
    close = ohlcv["close"].astype("float64")
    high = ohlcv["high"].astype("float64")
    low = ohlcv["low"].astype("float64")
    volume = ohlcv["volume"].astype("float64")
    log_close = np.log(close.where(close > 0))
    ret_1 = log_close.diff()

    frame = pd.DataFrame(index=ohlcv.index)

    # ---- momentum ------------------------------------------------------------
    for window in (1, 4, 12, 24, 48, 96):
        frame[f"ret_{window}"] = log_close.diff(window)
    frame["momentum_accel_4"] = frame["ret_4"] - frame["ret_4"].shift(4)
    frame["momentum_accel_12"] = frame["ret_12"] - frame["ret_12"].shift(12)
    frame["rsi_14"] = _rsi(close, int(cfg["rsi_period"]))
    ema_fast = close.ewm(span=int(cfg["macd_fast"]), adjust=False).mean()
    ema_slow = close.ewm(span=int(cfg["macd_slow"]), adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=int(cfg["macd_signal"]), adjust=False).mean()
    frame["macd"] = _safe_div(macd, close)
    frame["macd_signal"] = _safe_div(macd_signal, close)
    frame["macd_hist"] = _safe_div(macd - macd_signal, close)

    # ---- trend ---------------------------------------------------------------
    fast = close.ewm(span=int(cfg["ema_fast"]), adjust=False).mean()
    slow = close.ewm(span=int(cfg["ema_slow"]), adjust=False).mean()
    atr = _atr(high, low, close, int(cfg["atr_period"]))
    atr_pct = _safe_div(atr, close)
    adx, plus_di, minus_di = _adx(
        high, low, close, int(cfg["adx_period"])
    )
    frame["ema_fast_dist"] = _safe_div(close - fast, fast)
    frame["ema_slow_dist"] = _safe_div(close - slow, slow)
    frame["ema_fast_slope"] = _safe_div(fast.diff(4), atr)
    frame["ema_slow_slope"] = _safe_div(slow.diff(4), atr)
    frame["ema_spread"] = _safe_div(fast - slow, slow)
    frame["price_vs_fast"] = _safe_div(close, fast) - 1.0
    frame["price_vs_slow"] = _safe_div(close, slow) - 1.0
    frame["adx"] = adx
    frame["plus_di"] = plus_di
    frame["minus_di"] = minus_di
    frame["di_spread"] = plus_di - minus_di
    frame["atr_pct"] = atr_pct

    # ---- volatility ----------------------------------------------------------
    vol_windows = [int(w) for w in cfg["vol_windows"]]
    for window in vol_windows:
        frame[f"rv_{window}"] = ret_1.rolling(window, min_periods=window).std(ddof=0)
    base_window = 24 if 24 in vol_windows else max(vol_windows)
    rv_base = frame[f"rv_{base_window}"]
    frame["vol_percentile_96"] = rv_base.rolling(96, min_periods=48).rank(pct=True)
    frame["vol_of_vol_96"] = rv_base.rolling(96, min_periods=48).std(ddof=0)
    downside = ret_1.clip(upper=0.0)
    frame["downside_vol_24"] = downside.pow(2).rolling(24, min_periods=12).mean().pow(0.5)
    if "rv_96" in frame and "rv_24" in frame:
        frame["har_ratio_24_96"] = _safe_div(frame["rv_24"], frame["rv_96"])
    if "rv_12" in frame and "rv_96" in frame:
        frame["har_ratio_12_96"] = _safe_div(frame["rv_12"], frame["rv_96"])
    frame["vol_regime_code"] = np.select(
        [
            frame["vol_percentile_96"] < 0.33,
            frame["vol_percentile_96"] < 0.66,
        ],
        [0.0, 1.0],
        default=2.0,
    )

    # ---- causal market regime label (for reporting, not a target) ------------
    bull = (fast > slow) & (adx >= 20.0)
    bear = (fast < slow) & (adx >= 20.0)
    market_regime = pd.Series("SIDEWAYS", index=ohlcv.index, dtype="object")
    market_regime.loc[bull] = "BULL"
    market_regime.loc[bear] = "BEAR"
    market_regime.loc[adx.isna()] = pd.NA
    frame["market_bull"] = (market_regime == "BULL").astype("float64").where(adx.notna())
    frame["market_bear"] = (market_regime == "BEAR").astype("float64").where(adx.notna())

    vol_regime = pd.Series("MID", index=ohlcv.index, dtype="object")
    vol_regime.loc[frame["vol_regime_code"] <= 0] = "LOW"
    vol_regime.loc[frame["vol_regime_code"] >= 2] = "HIGH"
    vol_regime.loc[frame["vol_percentile_96"].isna()] = pd.NA

    # ---- regime --------------------------------------------------------------
    regimes_available = False
    if regime is not None and getattr(regime, "probabilities", None) is not None:
        probs = regime.probabilities.reindex(frame.index)
        if not probs.empty:
            columns = list(probs.columns)
            # Drop the last state as the reference category; K probabilities plus
            # an intercept are collinear.
            keep = columns[:-1] if len(columns) > 1 else columns
            for column in keep:
                frame[f"hmm_{column}"] = probs[column].astype("float64")
            if getattr(regime, "ages", None) is not None:
                frame["hmm_age"] = regime.ages.reindex(frame.index).astype("float64")
            if getattr(regime, "entropy", None) is not None:
                frame["hmm_entropy"] = regime.entropy.reindex(frame.index).astype("float64")
            if getattr(regime, "prob_transition", None) is not None:
                frame["hmm_prob_transition"] = regime.prob_transition.reindex(
                    frame.index
                ).astype("float64")
            regimes_available = bool(
                np.isfinite(frame[[c for c in frame.columns if c.startswith("hmm_")]]
                             .to_numpy(dtype="float64")).any()
            )

    # ---- volume --------------------------------------------------------------
    volume_window = int(cfg["volume_window"])
    volume_change = volume.pct_change()
    volume_mean = volume.rolling(volume_window, min_periods=volume_window).mean()
    volume_std = volume.rolling(volume_window, min_periods=volume_window).std(ddof=0)
    frame["volume_change"] = volume_change.replace([np.inf, -np.inf], np.nan)
    frame["volume_zscore"] = _safe_div(volume - volume_mean, volume_std)
    frame["volume_ma_ratio"] = _safe_div(volume, volume_mean)
    frame["return_volume_corr_24"] = ret_1.rolling(24, min_periods=12).corr(volume_change)
    obv = (np.sign(ret_1).fillna(0.0) * volume).cumsum()
    frame["obv_slope_12"] = _safe_div(obv.diff(12), volume.rolling(12).sum())

    # ---- time ----------------------------------------------------------------
    hour = frame.index.hour + frame.index.minute / 60.0
    frame["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    frame["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    dow = frame.index.dayofweek.astype("float64")
    frame["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    frame["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    sessions = _session_labels(frame.index)
    for name in ("asia", "london", "new_york", "off_hours"):
        frame[f"session_{name}"] = (sessions == name).astype("float64")

    # Replace infinities once, then tag groups.
    frame = frame.replace([np.inf, -np.inf], np.nan)
    group_map: Dict[str, List[str]] = {g: [] for g in FEATURE_GROUPS}
    for column in frame.columns:
        group_map.setdefault(_group_of(column), []).append(column)
    selected_groups = list(settings.features.get("groups", FEATURE_GROUPS[:6]))
    columns = [c for g in selected_groups for c in group_map.get(g, [])]
    # Keep a deterministic order and drop duplicate group hits.
    columns = list(dict.fromkeys(columns))

    return FeatureBundle(
        frame=frame,
        columns=columns,
        groups=group_map,
        market_regime=market_regime,
        vol_regime=vol_regime,
        rv_per_bar=rv_base.astype("float64"),
        regimes_available=regimes_available,
    )


def feature_importance_frame(importance: Mapping[str, float]) -> pd.DataFrame:
    frame = pd.DataFrame(
        [{"feature": str(k), "importance": float(v)} for k, v in importance.items()]
    )
    if frame.empty:
        return pd.DataFrame(columns=["feature", "importance", "group", "share"])
    frame["group"] = frame["feature"].map(_group_of)
    total = float(frame["importance"].sum())
    frame["share"] = frame["importance"] / total if total > 0 else 0.0
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)
