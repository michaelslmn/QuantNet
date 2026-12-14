"""
Data loading for BTC/USDT OHLCV candles.

Supported inputs
----------------
* ``.csv`` / ``.csv.gz``
* ``.parquet``

The loader is intentionally strict but *non-destructive*: it normalises column
names, localises / converts timestamps, sorts and removes duplicate timestamps
while recording what it did so the data-quality report can surface it. Nothing is
downloaded when a local dataset is supplied.

Timestamp convention
--------------------
A row stamped ``T`` is the candle whose **close** occurred at ``T``. Therefore all
features derived from row ``T`` are considered knowable at ``T``. If your execution
model can only act *after* ``T`` closes, set ``features.bar_lag = 1`` in the config,
which shifts every feature one bar backwards (see :mod:`src.features`).
"""

from __future__ import annotations

import gzip
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from .config import Config, resolve_path

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
REQUIRED_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")

#: Column aliases seen in the wild -> canonical name.
COLUMN_ALIASES: Dict[str, str] = {
    "timestamp": "timestamp",
    "ts": "timestamp",
    "time": "timestamp",
    "date": "timestamp",
    "datetime": "timestamp",
    "open_time": "timestamp",
    "opentime": "timestamp",
    "open": "open",
    "o": "open",
    "high": "high",
    "h": "high",
    "low": "low",
    "l": "low",
    "close": "close",
    "c": "close",
    "close_price": "close",
    "volume": "volume",
    "vol": "volume",
    "v": "volume",
    "base_volume": "volume",
    "quote_volume": "quote_volume",
    "quotevolume": "quote_volume",
    "trades": "trades",
    "number_of_trades": "trades",
}

#: Binance-style microsecond / millisecond epoch detection thresholds.
_EPOCH_UNIT_BOUNDS: tuple[tuple[float, str], ...] = (
    (1e11, "s"),
    (1e14, "ms"),
    (1e17, "us"),
    (1e20, "ns"),
)

#: Nominal duration of a pandas frequency alias, in minutes.
FREQ_MINUTES: Dict[str, int] = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "3h": 180, "4h": 240, "6h": 360, "12h": 720, "1d": 1440,
}


# --------------------------------------------------------------------------------------
# Frequency helpers
# --------------------------------------------------------------------------------------
def freq_to_timedelta(freq: str) -> pd.Timedelta:
    """Convert a pandas frequency alias (``'15m'``, ``'1h'``, ``'15min'``...) to a delta."""
    key = str(freq).strip().lower()
    if key in FREQ_MINUTES:
        return pd.Timedelta(minutes=FREQ_MINUTES[key])
    # pandas >= 2.2 deprecates 'T'/'H' in favour of 'min'/'h'
    normalised = key.replace("t", "min").replace("minin", "min")
    normalised = normalised.replace("h", "h") if normalised.endswith("h") else normalised
    return pd.to_timedelta(normalised)


def index_to_ns(index: pd.DatetimeIndex) -> np.ndarray:
    """Nanosecond int64 view of a DatetimeIndex.

    pandas >= 2.0 stores ``DatetimeIndex`` at a resolution that depends on the data
    (microseconds in pandas 3.x), so an explicit cast is required before doing integer
    arithmetic on timestamps.
    """
    return index.as_unit("ns").asi8


def timedelta_to_freq(td: pd.Timedelta) -> str:
    """Human-readable pandas offset alias for a ``Timedelta`` (``900s -> '15min'``)."""
    ns = int(pd.Timedelta(td).value)
    for unit, factor in (("D", 86_400_000_000_000), ("h", 3_600_000_000_000),
                         ("min", 60_000_000_000), ("s", 1_000_000_000),
                         ("ms", 1_000_000), ("us", 1_000), ("ns", 1)):
        if ns > 0 and ns % factor == 0 and ns // factor >= 1:
            return f"{int(ns // factor)}{unit}"
    return str(td)


def infer_freq(index: pd.DatetimeIndex) -> Optional[str]:
    """Infer a regular frequency from an index; ``None`` when irregular."""
    if len(index) < 3:
        return None
    inferred = pd.infer_freq(index)
    if inferred is not None:
        return inferred
    deltas = np.diff(index_to_ns(index))
    if deltas.size == 0:
        return None
    values, counts = np.unique(deltas, return_counts=True)
    if counts.max() / counts.sum() >= 0.95:
        return timedelta_to_freq(pd.Timedelta(int(values[int(np.argmax(counts))])))
    return None


# --------------------------------------------------------------------------------------
# Load result
# --------------------------------------------------------------------------------------
@dataclass
class LoadReport:
    """Bookkeeping for everything the loader changed."""

    source_path: str
    file_format: str
    n_rows_raw: int
    n_rows_loaded: int
    n_duplicate_timestamps_removed: int
    n_rows_dropped_outside_window: int
    was_sorted: bool
    timezone_detected: Optional[str]
    timezone_normalised: bool
    epoch_unit: Optional[str]
    column_mapping: Dict[str, str]
    extra_columns: list[str]
    inferred_freq: Optional[str]
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]
    notes: list[str]

    def to_dict(self) -> Dict[str, Any]:
        def _ts(value: Optional[pd.Timestamp]) -> Optional[str]:
            return None if value is None else pd.Timestamp(value).isoformat()
        return {
            "source_path": self.source_path,
            "file_format": self.file_format,
            "n_rows_raw": int(self.n_rows_raw),
            "n_rows_loaded": int(self.n_rows_loaded),
            "n_duplicate_timestamps_removed": int(self.n_duplicate_timestamps_removed),
            "n_rows_dropped_outside_window": int(self.n_rows_dropped_outside_window),
            "was_sorted": bool(self.was_sorted),
            "timezone_detected": self.timezone_detected,
            "timezone_normalised": bool(self.timezone_normalised),
            "epoch_unit": self.epoch_unit,
            "column_mapping": self.column_mapping,
            "extra_columns": self.extra_columns,
            "inferred_freq": self.inferred_freq,
            "start": _ts(self.start),
            "end": _ts(self.end),
            "notes": self.notes,
        }


# --------------------------------------------------------------------------------------
# Column normalisation
# --------------------------------------------------------------------------------------
def normalise_columns(df: pd.DataFrame, cfg: Optional[Config] = None) -> tuple[pd.DataFrame, Dict[str, str]]:
    """Map raw column names onto the canonical lowercase schema.

    Returns the frame with canonical columns first, plus a ``raw -> canonical`` map.
    """
    explicit = {}
    if cfg is not None:
        explicit = {
            "timestamp": cfg.get("data.timestamp_col", "timestamp"),
            "open": cfg.get("data.open_col", "open"),
            "high": cfg.get("data.high_col", "high"),
            "low": cfg.get("data.low_col", "low"),
            "close": cfg.get("data.close_col", "close"),
            "volume": cfg.get("data.volume_col", "volume"),
        }

    mapping: Dict[str, str] = {}
    lookup: Dict[str, str] = {}
    for raw in df.columns:
        key = str(raw).strip().lower()
        if key in explicit and explicit[key] == raw:
            lookup[key] = key
        canonical = COLUMN_ALIASES.get(key, key)
        lookup[key] = canonical
    for raw in df.columns:
        mapping[str(raw)] = lookup[str(raw).strip().lower()]

    out = df.rename(columns={raw: mapping[raw] for raw in df.columns})

    # If the configured timestamp column exists under a different case, promote it.
    for canonical in REQUIRED_COLUMNS + ("timestamp",):
        if canonical not in out.columns:
            fuzzy = [c for c in out.columns if str(c).strip().lower() == canonical]
            if len(fuzzy) == 1:
                out = out.rename(columns={fuzzy[0]: canonical})
                mapping[str(fuzzy[0])] = canonical

    ordered = [c for c in ("timestamp", *REQUIRED_COLUMNS) if c in out.columns]
    extra = [c for c in out.columns if c not in ordered]
    out = out[ordered + extra]
    return out, mapping


# --------------------------------------------------------------------------------------
# Timestamp parsing
# --------------------------------------------------------------------------------------
def _epoch_unit_magnitude(values: pd.Series) -> Optional[str]:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().sum() < max(3, int(0.5 * len(values))):
        return None
    median = float(numeric.dropna().abs().median())
    if median <= 0:
        return None
    for bound, unit in _EPOCH_UNIT_BOUNDS:
        if median < bound:
            return unit
    return None


def parse_timestamps(
    values: pd.Series,
    naive_tz: str = "UTC",
    target_tz: str = "UTC",
) -> tuple[pd.Series, Optional[str], Optional[str], bool]:
    """Parse a timestamp column into a timezone-aware series in ``target_tz``.

    Handles: naive datetimes, tz-aware datetimes (mixed offsets), and integer epochs
    in seconds / milliseconds / microseconds / nanoseconds.

    Returns ``(series, detected_tz, epoch_unit, was_normalised)``.
    """
    detected_tz: Optional[str] = None
    epoch_unit: Optional[str] = None
    notes: list[str] = []

    if pd.api.types.is_numeric_dtype(values):
        epoch_unit = _epoch_unit_magnitude(values)
        if epoch_unit is not None:
            parsed = pd.to_datetime(values, unit=epoch_unit, utc=True)
            notes.append(f"numeric timestamps parsed as epoch {epoch_unit}")
            return pd.Series(parsed, index=values.index), detected_tz, epoch_unit, True

    as_str = values.astype("string")
    is_epoch_string = as_str.str.fullmatch(r"\s*\d{9,19}(\.\d+)?\s*").fillna(False)
    if bool(is_epoch_string.mean() > 0.9):
        numeric = pd.to_numeric(values, errors="coerce")
        epoch_unit = _epoch_unit_magnitude(values)
        if epoch_unit is not None:
            return (pd.Series(pd.to_datetime(numeric, unit=epoch_unit, utc=True), index=values.index),
                    detected_tz, epoch_unit, True)

    try:
        parsed = pd.to_datetime(as_str, format="ISO8601", utc=True, errors="coerce")
    except (ValueError, TypeError):
        parsed = pd.to_datetime(values, utc=True, errors="coerce")

    bad = int(parsed.isna().sum())
    if bad:
        fallback = pd.to_datetime(values, utc=True, errors="coerce")
        parsed = fallback
        notes.append(f"{bad} unparseable timestamps coerced with the permissive parser")

    result = pd.Series(parsed, index=values.index)
    if isinstance(result.dtype, pd.DatetimeTZDtype):
        detected_tz = str(result.dt.tz)
    return result, detected_tz, epoch_unit, bool(notes)


# --------------------------------------------------------------------------------------
# Core loader
# --------------------------------------------------------------------------------------
def load_ohlcv(
    path: str | os.PathLike[str],
    cfg: Optional[Config] = None,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> tuple[pd.DataFrame, LoadReport]:
    """Load an OHLCV dataset into a canonical, tz-aware, de-duplicated frame.

    The returned frame is indexed by a UTC ``DatetimeIndex`` named ``timestamp`` with
    canonical lowercase columns ``open, high, low, close, volume`` first.

    Parameters
    ----------
    path:
        ``.csv`` / ``.csv.gz`` / ``.parquet`` file. Relative paths resolve against
        the project root.
    cfg:
        Optional :class:`~src.config.Config` used for column names and timezones.
    start, end:
        Optional inclusive ISO strings overriding the config window.

    Returns
    -------
    (frame, report)
    """
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Data file not found: {resolved}\n"
            "This project never downloads data implicitly. Point 'data.path' at a "
            "local CSV or Parquet file containing BTC/USDT 15m OHLCV."
        )
    raw, file_format = _read_raw_frame(resolved)
    return _normalise_ohlcv(
        raw, cfg, source_label=str(resolved), file_format=file_format,
        start=start, end=end,
    )


def _read_raw_frame(resolved: Path) -> tuple[pd.DataFrame, str]:
    """Read a supported OHLCV file into a raw DataFrame, sniffing the format."""
    suffix = resolved.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(resolved), "parquet"
    if suffix in {".csv", ".gz", ".txt"}:
        if suffix == ".gz":
            with gzip.open(resolved, "rb") as fh:
                return pd.read_csv(fh), "csv"
        return pd.read_csv(resolved), "csv"
    if suffix in {".zip"}:
        raise ValueError(
            f"Unsupported data format {suffix!r}; expected .csv or .parquet. "
            "Decompress the archive and upload the inner file."
        )
    raise ValueError(f"Unsupported data format {suffix!r}; expected .csv or .parquet")


def _normalise_ohlcv(
    raw: pd.DataFrame,
    cfg: Optional[Config],
    *,
    source_label: str,
    file_format: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> tuple[pd.DataFrame, LoadReport]:
    """Validate and canonicalise a raw OHLCV frame. Shared by every entry point."""
    n_rows_raw = len(raw)
    df, mapping = normalise_columns(raw, cfg)

    if "timestamp" not in df.columns:
        # A frame written with a DatetimeIndex (very common for parquet round-trips)
        # carries no timestamp column. Undo the index before falling back to sniffing,
        # otherwise the fallback below picks the first *numeric* column -- which is
        # `open` -- and silently renames the open price to "timestamp".
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            if df.columns[0] != "timestamp":
                df = df.rename(columns={df.columns[0]: "timestamp"})
                mapping[str(df.columns[0])] = "timestamp"
    if "timestamp" not in df.columns:
        # Fall back to the first datetime-looking column.
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]) or pd.api.types.is_numeric_dtype(df[col]):
                df = df.rename(columns={col: "timestamp"})
                mapping[str(col)] = "timestamp"
                break
    if "timestamp" not in df.columns:
        raise KeyError(
            "No timestamp column found. Expected one of "
            f"{sorted(set(COLUMN_ALIASES) - {'o', 'h', 'l', 'c', 'v'})}"
        )

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required OHLCV columns: {missing}")

    naive_tz = cfg.get("data.naive_tz", "UTC") if cfg is not None else "UTC"
    target_tz = cfg.get("data.timezone", "UTC") if cfg is not None else "UTC"

    ts, detected_tz, epoch_unit, was_normalised = parse_timestamps(df["timestamp"], naive_tz, target_tz)
    try:
        ts = ts.dt.tz_convert(target_tz)
    except (TypeError, AttributeError):  # pragma: no cover - defensive
        ts = ts.dt.tz_localize(naive_tz).dt.tz_convert(target_tz)

    df = df.drop(columns=["timestamp"])
    df.insert(0, "timestamp", ts)

    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    extra_columns = [c for c in df.columns if c not in ("timestamp", *REQUIRED_COLUMNS)]

    # -- sort / de-duplicate ---------------------------------------------------
    was_sorted = bool(df["timestamp"].is_monotonic_increasing)
    df = df.sort_values("timestamp", kind="mergesort")  # stable: keeps first duplicate
    n_dupes = int(df["timestamp"].duplicated(keep="first").sum())
    df = df.loc[~df["timestamp"].duplicated(keep="first")].copy()

    df = df.set_index("timestamp")
    df.index.name = "timestamp"

    # -- optional window -------------------------------------------------------
    cfg_start = start or (cfg.get("data.start") if cfg is not None else None)
    cfg_end = end or (cfg.get("data.end") if cfg is not None else None)
    n_dropped = 0
    if cfg_start:
        ts_start = pd.Timestamp(cfg_start)
        ts_start = ts_start.tz_localize(naive_tz).tz_convert(target_tz) if ts_start.tzinfo is None else ts_start.tz_convert(target_tz)
        mask = df.index >= ts_start
        n_dropped += int((~mask).sum())
        df = df.loc[mask]
    if cfg_end:
        ts_end = pd.Timestamp(cfg_end)
        ts_end = ts_end.tz_localize(naive_tz).tz_convert(target_tz) if ts_end.tzinfo is None else ts_end.tz_convert(target_tz)
        mask = df.index < ts_end
        n_dropped += int((~mask).sum())
        df = df.loc[mask]

    inferred_freq = infer_freq(df.index)

    report = LoadReport(
        source_path=source_label,
        file_format=file_format,
        n_rows_raw=n_rows_raw,
        n_rows_loaded=len(df),
        n_duplicate_timestamps_removed=n_dupes,
        n_rows_dropped_outside_window=n_dropped,
        was_sorted=was_sorted,
        timezone_detected=detected_tz,
        timezone_normalised=was_normalised or detected_tz is not None,
        epoch_unit=epoch_unit,
        column_mapping=mapping,
        extra_columns=extra_columns,
        inferred_freq=inferred_freq,
        start=df.index[0] if len(df) else None,
        end=df.index[-1] if len(df) else None,
        notes=[],
    )

    # Store the plain dict, not the dataclass. `DataFrame.attrs` is serialised by
    # `to_parquet`, and a dataclass is not JSON serialisable, so attaching the
    # LoadReport object itself made every parquet write fail with
    # "TypeError: Object of type LoadReport is not JSON serializable".
    df.attrs["load_report"] = report.to_dict()
    return df, report


def load_ohlcv_bytes(
    data: bytes,
    filename: str,
    cfg: Optional[Config] = None,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> tuple[pd.DataFrame, LoadReport]:
    """Load OHLCV from an in-memory upload, reusing the full validation pipeline.

    The format is inferred from ``filename``'s extension, exactly as for a path. Going
    through :func:`_normalise_ohlcv` rather than re-implementing parsing means an
    uploaded file is held to identical column, timezone, and integrity rules as one on
    disk - an upload can never quietly bypass validation.
    """
    suffix = Path(str(filename)).suffix.lower()
    if suffix in {".parquet", ".pq"}:
        raw = pd.read_parquet(io.BytesIO(data))
        file_format = "parquet"
    elif suffix in {".csv", ".gz", ".txt"}:
        if suffix == ".gz":
            raw = pd.read_csv(io.BytesIO(data), compression="gzip")
        else:
            raw = pd.read_csv(io.BytesIO(data))
        file_format = "csv"
    else:
        raise ValueError(
            f"Unsupported upload format {suffix or '(no extension)'!r}; "
            "expected a .csv or .parquet file."
        )
    return _normalise_ohlcv(
        raw, cfg, source_label=str(filename), file_format=file_format,
        start=start, end=end,
    )


# --------------------------------------------------------------------------------------
# Causal resampling (only for coarser source timeframes)
# --------------------------------------------------------------------------------------
def resample_ohlcv(
    df: pd.DataFrame,
    rule: str,
    *,
    agg: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """Resample candles to a coarser timeframe **causally**.

    Each output bucket is labelled by its *opening* timestamp and only aggregates
    bars whose timestamps fall inside ``[label, label + rule)``. No bucket ever
    contains a bar from the future, so this is safe for feature construction.

    ``agg`` defaults to the standard OHLCV aggregation.
    """
    if agg is None:
        agg = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    present = {k: v for k, v in agg.items() if k in df.columns}
    if "volume" not in present:
        present["volume"] = "sum"
    out = df.resample(rule, label="left", closed="left", origin="epoch").agg(present)
    return out.dropna(how="all")


# --------------------------------------------------------------------------------------
# Convenience
# --------------------------------------------------------------------------------------
def head_tail(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Small preview helper used by the CLI reports."""
    if len(df) <= 2 * n:
        return df
    return pd.concat([df.head(n), df.tail(n)])


def split_features_and_prices(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:
    """Split a frame into ``(close_prices, feature_frame)``.

    Used by the evaluator: future outcomes must be derived from *prices*, while
    predictions are derived from *features*. Keeping the two separate makes leakage
    structurally impossible.
    """
    if "close" not in df.columns:
        raise KeyError("Expected a 'close' column")
    prices = df["close"].astype("float64")
    features = df.drop(columns=[c for c in ("open", "high", "low", "close", "volume") if c in df.columns])
    return prices, features
