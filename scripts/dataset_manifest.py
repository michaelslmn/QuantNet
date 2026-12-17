#!/usr/bin/env python3
"""Validation, checksum and manifest helpers for the bundled OHLCV dataset.

Used by ``scripts/update_data_from_binance.py`` before it touches the committed Parquet
file, and by ``scripts/finalize_dataset_manifest.py`` when the workflow fills in the
resulting commit SHA. Keeping this logic in one place means the bytes that are hashed,
validated and described by the manifest are always the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = "data/dataset_manifest.json"
DEFAULT_DATA_FILE = "data/sincestart.parquet"
PENDING_VERSION = "PENDING_COMMIT_SHA"

REQUIRED_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class DatasetValidationError(RuntimeError):
    """Raised when a candidate Parquet file must never be committed."""


def sha256_file(path: Path) -> str:
    """Return the SHA256 of the file's actual bytes, without loading it all at once."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_parquet_magic(path: Path) -> None:
    """Parquet files must start *and* end with ``PAR1``."""
    size = path.stat().st_size
    if size < 8:
        raise DatasetValidationError(f"{path.name}: file is too small to be Parquet ({size} bytes)")
    with open(path, "rb") as handle:
        head = handle.read(4)
        handle.seek(-4, 2)
        foot = handle.read(4)
    if head != b"PAR1" or foot != b"PAR1":
        raise DatasetValidationError(
            f"{path.name}: invalid Parquet magic bytes (head={head!r}, foot={foot!r})"
        )


def _interval_step(interval: str) -> pd.Timedelta:
    """Convert a Binance interval string such as ``15m`` to a Timedelta."""
    key = str(interval).strip()
    units = {"m": "minutes", "h": "hours", "d": "days", "w": "weeks"}
    unit = units.get(key[-1:].lower()) if key else None
    if unit is None:
        raise DatasetValidationError(f"Unsupported interval {interval!r}")
    try:
        amount = int(key[:-1])
    except ValueError as exc:
        raise DatasetValidationError(f"Unsupported interval {interval!r}") from exc
    return pd.Timedelta(**{unit: amount})


def validate_dataset(path: Path, interval: str) -> Dict[str, Any]:
    """Fully validate a candidate Parquet file and return descriptive statistics.

    The caller must only replace the committed dataset after this function returns.
    Gaps are reported rather than treated as errors: exchanges really do miss bars,
    and hiding that fact would be worse than showing it.
    """
    check_parquet_magic(path)

    try:
        table = pq.read_table(path)
    except Exception as exc:  # pragma: no cover - depends on pyarrow internals
        raise DatasetValidationError(f"{path.name}: PyArrow cannot read the file: {exc}") from exc

    try:
        frame = table.to_pandas()
    except Exception as exc:  # pragma: no cover - defensive
        raise DatasetValidationError(f"{path.name}: cannot convert Parquet to a frame: {exc}") from exc

    if len(frame) == 0:
        raise DatasetValidationError(f"{path.name}: dataset is empty")

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DatasetValidationError(
            f"{path.name}: missing required column(s): {', '.join(missing)}"
        )

    timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    bad_timestamps = int(timestamps.isna().sum())
    if bad_timestamps:
        raise DatasetValidationError(
            f"{path.name}: {bad_timestamps:,} missing or invalid timestamp(s)"
        )
    index = pd.DatetimeIndex(timestamps, name="timestamp")
    duplicate_count = int(index.duplicated().sum())
    if duplicate_count:
        raise DatasetValidationError(
            f"{path.name}: {duplicate_count:,} duplicate timestamp(s)"
        )
    if not index.is_monotonic_increasing:
        raise DatasetValidationError(f"{path.name}: timestamps are not chronologically ordered")

    for column in OHLCV_COLUMNS:
        values = pd.to_numeric(frame[column], errors="coerce")
        invalid = int((values.isna() | ~np.isfinite(values.to_numpy(dtype="float64"))).sum())
        if invalid:
            raise DatasetValidationError(
                f"{path.name}: {invalid:,} missing or invalid {column} value(s)"
            )
        frame[column] = values.astype("float64")

    high, low = frame["high"], frame["low"]
    open_, close = frame["open"], frame["close"]
    problems: list[str] = []
    for label, mask in (
        ("high < low", high < low),
        ("high < open", high < open_),
        ("high < close", high < close),
        ("low > open", low > open_),
        ("low > close", low > close),
        ("volume < 0", frame["volume"] < 0),
    ):
        count = int(mask.sum())
        if count:
            problems.append(f"{count:,} row(s) with {label}")
    if problems:
        raise DatasetValidationError(f"{path.name}: " + "; ".join(problems))

    step = _interval_step(interval)
    deltas = index.to_series().diff().dropna()
    gaps = deltas[deltas > step]
    largest_gap = str(gaps.max()) if len(gaps) else None
    first_gap_at = gaps.index[0].isoformat() if len(gaps) else None

    return {
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "first": index[0].isoformat(),
        "last": index[-1].isoformat(),
        "duplicate_count": duplicate_count,
        "gap_count": int(len(gaps)),
        "largest_gap": largest_gap,
        "first_gap_at": first_gap_at,
        "interval": str(interval),
    }


def dataset_version(*, symbol: str, timeframe: str, latest_candle: str, sha256: str) -> str:
    """Deterministic, non-circular version derived from the actual dataset bytes."""
    safe_candle = latest_candle.replace(":", "").replace("-", "").replace("+00:00", "Z")
    return f"{symbol.lower()}-{timeframe}-{safe_candle}-{sha256[:12]}"


def build_manifest(
    path: Path,
    stats: Dict[str, Any],
    *,
    symbol: str,
    timeframe: str,
    version: Optional[str] = None,
    updated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the manifest from the validated file on disk, not from assumptions."""
    try:
        file_label = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        file_label = path.name
    checksum = sha256_file(path)
    latest_candle = str(stats["last"])
    return {
        "dataset": symbol,
        "timeframe": timeframe,
        "file": file_label,
        "version": version
        or dataset_version(
            symbol=symbol,
            timeframe=timeframe,
            latest_candle=latest_candle,
            sha256=checksum,
        ),
        "sha256": checksum,
        "updated_at": updated_at or datetime.now(timezone.utc).isoformat(),
        "latest_candle": latest_candle,
        "latest_completed_candle": latest_candle,
        "rows": int(stats["rows"]),
        "columns": list(stats["columns"]),
    }


def write_manifest(manifest: Dict[str, Any], path: Optional[Path] = None) -> Path:
    destination = path or (ROOT / MANIFEST_PATH)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination


def read_manifest(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    source = path or (ROOT / MANIFEST_PATH)
    if not source.exists():
        return None
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def manifest_is_current(
    existing: Optional[Dict[str, Any]], expected: Dict[str, Any]
) -> bool:
    """True only when the manifest already describes the committed file accurately."""
    if not existing:
        return False
    for key in (
        "dataset",
        "timeframe",
        "file",
        "sha256",
        "latest_candle",
        "latest_completed_candle",
        "rows",
        "columns",
        "version",
    ):
        if existing.get(key) != expected.get(key):
            return False
    return True


def is_commit_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_COMMIT_SHA_RE.fullmatch(value.lower()))
