"""
Causal feature engineering for BTC/USDT 15m regime detection.

Guarantees
----------
Every column produced here is a function of candles ``<= T`` only. This is enforced
structurally: **no operation in this module uses a negative shift, a centred window,
or an interpolation across future bars.** All rolling / exponential operators are
right-aligned (the default in pandas), and every window's last element is bar ``T``.

Because many technical-analysis libraries make it easy to leak, the indicators below
are implemented from first principles (Wilder smoothing, EMA, MACD, ADX) rather than
delegated, so the causality is auditable line by line.

Timestamp convention
--------------------
A row stamped ``T`` is the candle that *closed* at ``T``. All features for row ``T``
therefore use data up to and including ``T``. Set ``features.bar_lag = 1`` to shift
every feature one bar backwards when your execution model can only trade after ``T``
has closed (i.e. act on ``T+1``).

Multi-timeframe
---------------
The 1h / 3h / 6h features are built from *trailing* 15m windows (4 / 12 / 24 bars).
Resampling forward in time (e.g. pandas ``resample(...).last()`` on a label-left grid)
would embed future information, so it is never used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import Config

TRADING_DAYS_PER_YEAR = 365.0
MINUTES_PER_YEAR = 365.0 * 24.0 * 60.0


# --------------------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------------------
@dataclass
class FeatureBundle:
    """All computed features plus the bookkeeping the rest of the pipeline needs."""

    frame: pd.DataFrame
    hmm_columns: List[str]
    evidence_columns: List[str]
    params: Dict[str, Any] = field(default_factory=dict)
    warmup_bars: int = 0
    n_rows_input: int = 0
    bar_lag: int = 0
    windows: Dict[str, int] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return len(self.frame)

    def matrix(self) -> pd.DataFrame:
        """The exact, ordered feature matrix that will be fed to the scaler/HMM."""
        return self.frame.loc[:, self.hmm_columns]

    def ready_mask(self) -> np.ndarray:
        """Boolean mask of rows whose HMM features are fully finite."""
        sub = self.frame.loc[:, self.hmm_columns]
        return np.isfinite(sub.to_numpy(dtype="float64")).all(axis=1)

    def drop_not_ready(self) -> "FeatureBundle":
        mask = self.ready_mask()
        if mask.all():
            return self
        trimmed = self.frame.loc[mask].copy()
        new_bundle = FeatureBundle(
            frame=trimmed,
            hmm_columns=list(self.hmm_columns),
            evidence_columns=list(self.evidence_columns),
            params=dict(self.params),
            warmup_bars=self.warmup_bars,
            n_rows_input=self.n_rows_input,
            bar_lag=self.bar_lag,
            windows=dict(self.windows),
        )
        return new_bundle

    def summary(self) -> pd.DataFrame:
        """Per-feature descriptive statistics (used for the DQ / feature report)."""
        rows = []
        for col in self.hmm_columns:
            s = self.frame[col].astype("float64")
            rows.append({
                "feature": col,
                "role": "hmm_input",
                "mean": float(s.mean()),
                "std": float(s.std()),
                "min": float(s.min()),
                "p01": float(s.quantile(0.01)),
                "median": float(s.median()),
                "p99": float(s.quantile(0.99)),
                "max": float(s.max()),
                "n_nan": int(s.isna().sum()),
            })
        for col in self.evidence_columns:
            if col in self.frame.columns:
                s = self.frame[col].astype("float64")
                rows.append({
                    "feature": col,
                    "role": "evidence_only",
                    "mean": float(s.mean()),
                    "std": float(s.std()),
                    "min": float(s.min()),
                    "p01": float(s.quantile(0.01)),
                    "median": float(s.median()),
                    "p99": float(s.quantile(0.99)),
                    "max": float(s.max()),
                    "n_nan": int(s.isna().sum()),
                })
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Primitive causal operators
# --------------------------------------------------------------------------------------
def rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's Running Moving Average (= ``ewm(alpha=1/period, adjust=False)``).

    Causality: the value at ``T`` depends on ``series[<=T]`` only. ``min_periods``
    forces a warm-up of NaNs instead of seeding with a global mean.
    """
    period = max(1, int(period))
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average, right-aligned and causal."""
    span = max(1, int(span))
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rolling_std(series: pd.Series, window: int, min_periods: Optional[int] = None) -> pd.Series:
    """Right-aligned rolling standard deviation. Never centred."""
    window = max(2, int(window))
    mp = window if min_periods is None else int(min_periods)
    return series.rolling(window=window, min_periods=mp).std(ddof=1)


def log_return(close: pd.Series, periods: int = 1) -> pd.Series:
    """Cumulative log return over ``periods`` bars: ``log(c_t / c_{t-periods})``."""
    log_close = np.log(close.astype("float64"))
    return log_close - log_close.shift(periods)


# --------------------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------------------
def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Wilder's True Range. Uses ``close_{t-1}`` -> causal."""
    prev_close = close.shift(1)
    a = high - low
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    tr = pd.concat([a, b, c], axis=1).max(axis=1)
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range (Wilder smoothed)."""
    return rma(true_range(high, low, close), period)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI. Only ``close[<=T]`` is used."""
    delta = close.astype("float64").diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # avg_loss == 0 with avg_gain > 0 -> RSI = 100; both zero -> flat, set 50.
    out = out.where(avg_loss > 0, np.where(avg_gain > 0, 100.0, 50.0))
    return out


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return ``(macd, signal_line, histogram)`` - all causal EMAs."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Wilder's ADX. Returns ``(adx, plus_di, minus_di)`` - all causal."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
        dtype="float64",
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
        dtype="float64",
    )
    plus_dm.iloc[0] = 0.0
    minus_dm.iloc[0] = 0.0

    tr = true_range(high, low, close)
    atr_ = rma(tr, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * rma(plus_dm, period) / atr_.replace(0.0, np.nan)
        minus_di = 100.0 * rma(minus_dm, period) / atr_.replace(0.0, np.nan)
        di_sum = plus_di + minus_di
        dx = 100.0 * (plus_di - minus_di).abs() / di_sum.replace(0.0, np.nan)

    adx_ = rma(dx.fillna(0.0), period)
    # A zero ATR means a flat market: DX is undefined, report ADX = 0 (no trend).
    adx_ = adx_.where(atr_ > 0, 0.0)
    adx_ = adx_.clip(lower=0.0, upper=100.0)
    plus_di = plus_di.fillna(0.0).clip(lower=0.0, upper=100.0)
    minus_di = minus_di.fillna(0.0).clip(lower=0.0, upper=100.0)
    return adx_, plus_di, minus_di


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """Right-aligned z-score. The window ends at ``T``."""
    mu = series.rolling(window=window, min_periods=window).mean()
    sd = series.rolling(window=window, min_periods=window).std(ddof=1)
    return (series - mu) / sd.replace(0.0, np.nan)


def normalised_slope(series: pd.Series, lookback: int) -> pd.Series:
    """``(x_t - x_{t-lookback}) / x_{t-lookback}`` - dimensionless trend slope."""
    past = series.shift(lookback)
    return (series - past) / past.replace(0.0, np.nan)


# --------------------------------------------------------------------------------------
# Feature blocks
# --------------------------------------------------------------------------------------
def _block_returns(close: pd.Series, windows: Dict[str, int], out: Dict[str, pd.Series]) -> List[str]:
    cols: List[str] = []
    lr1 = log_return(close, 1)
    out["log_return_15m"] = lr1
    cols.append("log_return_15m")
    for label, bars in windows.items():
        if label == "1h":
            out["return_1h"] = log_return(close, bars)
            cols.append("return_1h")
    for label, bars in windows.items():
        if label == "3h":
            out["return_3h"] = log_return(close, bars)
            cols.append("return_3h")
    for label, bars in windows.items():
        if label == "6h":
            out["return_6h"] = log_return(close, bars)
            cols.append("return_6h")
    return cols


def _block_volatility(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    windows: Dict[str, int],
    params: Dict[str, Any],
    out: Dict[str, pd.Series],
) -> tuple[List[str], Dict[str, pd.Series]]:
    lr1 = log_return(close, 1)
    cols: List[str] = []
    evidence: Dict[str, pd.Series] = {}
    for label, bars in windows.items():
        if label in {"1h", "3h", "6h"}:
            name = f"realized_vol_{label}"
            out[name] = rolling_std(lr1, bars) * np.sqrt(bars)
            cols.append(name)
    day = windows.get("24h", 96)
    out["realized_vol_annualized"] = rolling_std(lr1, day) * np.sqrt(day * TRADING_DAYS_PER_YEAR)
    cols.append("realized_vol_annualized")

    atr_ = atr(high, low, close, params.get("atr_period", 14))
    out["atr_raw"] = atr_
    evidence["atr_raw"] = atr_
    out["atr_percent"] = 100.0 * atr_ / close.replace(0.0, np.nan)
    cols.append("atr_percent")
    return cols, evidence


def _block_trend(
    close: pd.Series,
    params: Dict[str, Any],
    out: Dict[str, pd.Series],
) -> tuple[List[str], Dict[str, pd.Series]]:
    cols: List[str] = []
    evidence: Dict[str, pd.Series] = {}
    fast = int(params.get("ema_fast", 20))
    mid = int(params.get("ema_mid", 50))
    slow = int(params.get("ema_slow", 100))
    lookback = int(params.get("ema_slope_lookback", 8))

    for name, span in (("ema_20", fast), ("ema_50", mid), ("ema_100", slow)):
        out[name] = ema(close, span)
        evidence[name] = out[name]
        out[f"price_vs_{name}"] = close / out[name].replace(0.0, np.nan) - 1.0
        cols.append(f"price_vs_{name}")

    slope = normalised_slope(out["ema_20"], lookback)
    out["ema_slope"] = slope
    evidence["ema_slope"] = slope
    cols.append("ema_slope")

    out["ema_slope_slow"] = normalised_slope(out["ema_50"], lookback)
    cols.append("ema_slope_slow")
    return cols, evidence


def _block_momentum(
    close: pd.Series,
    params: Dict[str, Any],
    out: Dict[str, pd.Series],
) -> List[str]:
    cols: List[str] = []
    rsi_ = rsi(close, params.get("rsi_period", 14))
    out["rsi"] = rsi_
    out["rsi_scaled"] = (rsi_ - 50.0) / 50.0
    cols += ["rsi_scaled"]

    roc_period = int(params.get("roc_period", 12))
    out["roc"] = close / close.shift(roc_period).replace(0.0, np.nan) - 1.0
    cols.append("roc")

    macd_line, signal_line, hist = macd(
        close,
        int(params.get("macd_fast", 12)),
        int(params.get("macd_slow", 26)),
        int(params.get("macd_signal", 9)),
    )
    denom = close.replace(0.0, np.nan)
    out["macd"] = macd_line / denom
    out["macd_signal"] = signal_line / denom
    out["macd_histogram"] = hist / denom
    cols += ["macd", "macd_histogram"]
    return cols


def _block_range(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    params: Dict[str, Any],
    out: Dict[str, pd.Series],
) -> tuple[List[str], Dict[str, pd.Series]]:
    cols: List[str] = []
    evidence: Dict[str, pd.Series] = {}
    hl = high - low
    out["high_low_range"] = hl
    evidence["high_low_range"] = hl

    denom_close = close.replace(0.0, np.nan)
    out["range_percent"] = hl / denom_close
    cols.append("range_percent")

    span = (high - low).replace(0.0, np.nan)
    out["close_position_in_range"] = ((close - low) / span).clip(lower=0.0, upper=1.0).fillna(0.5)
    cols.append("close_position_in_range")

    zwin = int(params.get("range_zscore_window", 96))
    out["range_zscore"] = rolling_zscore(out["range_percent"], zwin)
    cols.append("range_zscore")
    return cols, evidence


def _block_volume(
    volume: pd.Series,
    params: Dict[str, Any],
    out: Dict[str, pd.Series],
) -> tuple[List[str], Dict[str, pd.Series]]:
    cols: List[str] = []
    evidence: Dict[str, pd.Series] = {}
    vol = volume.astype("float64")
    prev = vol.shift(1)
    out["volume_change"] = (vol / prev.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan)
    out["volume_change"] = out["volume_change"].clip(lower=-10.0, upper=10.0)
    cols.append("volume_change")

    vwin = int(params.get("volume_zscore_window", 96))
    out["volume_zscore"] = rolling_zscore(vol, vwin)
    cols.append("volume_zscore")

    vol_mu = vol.rolling(window=vwin, min_periods=vwin).mean()
    out["volume_sma"] = vol_mu
    evidence["volume_sma"] = vol_mu
    return cols, evidence


def _block_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    params: Dict[str, Any],
    out: Dict[str, pd.Series],
) -> List[str]:
    adx_, plus_di, minus_di = adx(high, low, close, int(params.get("adx_period", 14)))
    out["adx"] = adx_
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di
    return ["adx", "plus_di", "minus_di"]


# --------------------------------------------------------------------------------------
# Master entry point
# --------------------------------------------------------------------------------------
def compute_features(
    df: pd.DataFrame,
    cfg: Optional[Config] = None,
    *,
    override: Optional[Dict[str, Any]] = None,
) -> FeatureBundle:
    """Compute the full causal feature set.

    Parameters
    ----------
    df:
        Canonical OHLCV frame, ``DatetimeIndex`` (UTC), columns
        ``open/high/low/close/volume``.
    cfg:
        Project configuration. When ``None`` a default configuration is loaded.
    override:
        Optional dict merged on top of the ``features`` config section.

    Returns
    -------
    :class:`FeatureBundle`
    """
    if cfg is None:
        from .config import load_config
        cfg = load_config()

    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            raise KeyError(f"compute_features requires column {col!r}; got {list(df.columns)}")

    features_cfg = cfg.section("features")
    if override:
        from .config import deep_merge
        features_cfg = deep_merge(features_cfg, override)

    params = dict(features_cfg.get("params", {}) or {})
    windows = {str(k): int(v) for k, v in (cfg.get("timeframes.windows", {}) or {}).items()}
    windows = windows or {"1h": 4, "3h": 12, "6h": 24, "24h": 96}
    bar_lag = int(features_cfg.get("bar_lag", 0) or 0)
    warmup = int(features_cfg.get("warmup_bars", 200) or 0)

    open_ = df["open"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    close = df["close"].astype("float64")
    volume = df["volume"].astype("float64")

    detail = features_cfg.get("detail", {}) or {}
    computed: Dict[str, pd.Series] = {}
    evidence: Dict[str, pd.Series] = {}

    # -- returns ---------------------------------------------------------------
    hmm_cols: List[str] = []
    if features_cfg.get("returns", True):
        block: Dict[str, pd.Series] = {}
        cols = _block_returns(close, windows, block)
        if detail.get("log_return_15m", True):
            hmm_cols += ["log_return_15m"]
        for name in ("return_1h", "return_3h", "return_6h"):
            if name in cols and detail.get(name, True):
                hmm_cols.append(name)
        computed.update(block)

    # -- volatility ------------------------------------------------------------
    if features_cfg.get("volatility", True):
        block, ev = _block_volatility(high, low, close, windows, params, computed)
        evidence.update(ev)
        for name in ("realized_vol_1h", "realized_vol_3h", "realized_vol_6h",
                     "realized_vol_annualized"):
            if name in block and detail.get(name, True):
                hmm_cols.append(name)
        if detail.get("atr_percent", True) and "atr_percent" in block:
            hmm_cols.append("atr_percent")

    # -- trend -----------------------------------------------------------------
    if features_cfg.get("trend", True):
        block, ev = _block_trend(close, params, computed)
        evidence.update(ev)
        for name in ("price_vs_ema_20", "price_vs_ema_50", "price_vs_ema_100",
                     "ema_slope", "ema_slope_slow"):
            if name in block and detail.get("price_vs_ema" if name.startswith("price_vs") else "ema_slope", True):
                hmm_cols.append(name)

    # -- momentum --------------------------------------------------------------
    if features_cfg.get("momentum", True):
        block = {}
        cols = _block_momentum(close, params, block)
        computed.update(block)
        if detail.get("rsi", True) and "rsi_scaled" in cols:
            hmm_cols.append("rsi_scaled")
        if detail.get("roc", True):
            hmm_cols.append("roc")
        if detail.get("macd", True):
            hmm_cols += [c for c in ("macd", "macd_histogram") if c in cols]

    # -- range -----------------------------------------------------------------
    if features_cfg.get("range", True):
        block, ev = _block_range(high, low, close, params, computed)
        evidence.update(ev)
        if detail.get("high_low_range", True):
            hmm_cols.append("range_percent")
        if detail.get("close_position_in_range", True):
            hmm_cols.append("close_position_in_range")
        if "range_zscore" in block and detail.get("close_position_in_range", True):
            hmm_cols.append("range_zscore")

    # -- volume ----------------------------------------------------------------
    if features_cfg.get("volume", True):
        block, ev = _block_volume(volume, params, computed)
        evidence.update(ev)
        if detail.get("volume_change", True):
            hmm_cols.append("volume_change")
        if detail.get("volume_zscore", True):
            hmm_cols.append("volume_zscore")

    # -- adx -------------------------------------------------------------------
    if features_cfg.get("adx", True):
        block = {}
        cols = _block_adx(high, low, close, params, block)
        computed.update(block)
        if detail.get("adx", True):
            hmm_cols.append("adx")
            if "plus_di" in cols and "minus_di" in cols:
                hmm_cols += ["plus_di", "minus_di"]

    # -- assemble --------------------------------------------------------------
    frame = pd.DataFrame(computed, index=df.index)
    evidence_frame = pd.DataFrame(evidence, index=df.index)

    # Deduplicate while preserving order.
    seen: set[str] = set()
    hmm_cols = [c for c in hmm_cols if not (c in seen or seen.add(c))]
    seen.clear()
    evidence_cols = [c for c in evidence_frame.columns if not (c in seen or seen.add(c))]
    evidence_cols = [c for c in evidence_cols if c not in set(hmm_cols)]

    excluded = set(features_cfg.get("excluded_from_hmm", []) or [])
    include = features_cfg.get("include", None)
    drop = set(features_cfg.get("exclude", []) or []) | excluded

    hmm_cols = [c for c in hmm_cols if c not in drop and c in frame.columns]
    if include:
        hmm_cols = [c for c in hmm_cols if c in set(include)]
    if not hmm_cols:
        raise ValueError("Feature selection produced an empty HMM input set")

    # -- optional global bar lag ----------------------------------------------
    if bar_lag > 0:
        all_names = hmm_cols + evidence_cols
        frame[all_names] = frame[all_names].shift(bar_lag)

    # -- hygiene ---------------------------------------------------------------
    numeric = frame[hmm_cols + evidence_cols].to_numpy(dtype="float64")
    frame[hmm_cols + evidence_cols] = pd.DataFrame(
        np.where(np.isfinite(numeric), numeric, np.nan),
        index=frame.index,
        columns=hmm_cols + evidence_cols,
    )
    if warmup > 0 and len(frame) > warmup:
        frame = frame.iloc[warmup:].copy()

    bundle = FeatureBundle(
        frame=frame,
        hmm_columns=hmm_cols,
        evidence_columns=evidence_cols,
        params=params,
        warmup_bars=warmup,
        n_rows_input=len(df),
        bar_lag=bar_lag,
        windows=windows,
    )
    return bundle.drop_not_ready()


# --------------------------------------------------------------------------------------
# Leakage guards (used by tests and by train.py as a self-audit)
# --------------------------------------------------------------------------------------
def assert_no_future_dependence(
    df: pd.DataFrame,
    cfg: Optional[Config] = None,
    *,
    n_probe: int = 6,
    min_rows: int = 400,
    tol: float = 0.0,
) -> pd.DataFrame:
    """Empirically prove that the feature matrix at ``T`` ignores candles after ``T``.

    Method
    ------
    Pick several cut points ``T``. Recompute features on the *truncated* frame
    ``df[:T]``. The last row of that truncated computation must equal the row of the
    full computation at ``T``. Any dependence on future candles changes at least one
    value, so this is a direct empirical test of the no-lookahead property.

    Returns
    -------
    A tidy frame with the maximum absolute difference per feature and cut point.
    """
    if len(df) < min_rows:
        raise ValueError(f"need at least {min_rows} rows to run the leakage probe, got {len(df)}")

    full = compute_features(df, cfg)
    n = len(full.frame)
    positions = np.linspace(max(int(0.1 * n), 60), n - 1, num=n_probe).astype(int)
    rows: List[Dict[str, Any]] = []

    for pos in positions:
        cut_index = full.frame.index[pos]
        mask = df.index <= cut_index
        if int(mask.sum()) < min_rows:
            continue
        truncated = compute_features(df.loc[mask], cfg)
        truncated = truncated.drop_not_ready()
        if cut_index not in truncated.frame.index:
            # Warm-up truncation can push the last row out; fall back to the latest
            # timestamp that both frames share.
            shared = truncated.frame.index.intersection(full.frame.index)
            if len(shared) == 0:
                continue
            shared = shared[shared <= cut_index]
            if len(shared) == 0:
                continue
            cut_index = shared[-1]

        full_row = full.frame.loc[cut_index]
        trunc_row = truncated.frame.loc[cut_index]
        for col in full.hmm_columns:
            a = float(full_row[col])
            b = float(trunc_row[col])
            rows.append({
                "cut_timestamp": pd.Timestamp(cut_index).isoformat(),
                "feature": col,
                "full": a,
                "truncated": b,
                "abs_diff": abs(a - b),
                "leak": abs(a - b) > tol,
            })

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values("abs_diff", ascending=False)
    return result


def features_touching_ohlcv(ohlcv: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Align an OHLCV frame with a feature frame on their common index."""
    common = ohlcv.index.intersection(features.index)
    return ohlcv.loc[common], features.loc[common]
