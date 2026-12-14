"""Upload ingestion tests for :func:`src.data_loader.load_ohlcv_bytes`.

The dashboard accepts a user-supplied CSV or Parquet file. The contract these tests
pin down is that an upload is held to *exactly* the same standard as a file on disk:
same canonical columns, same timezone normalisation, same integrity errors. If the
upload path ever became laxer than the disk path, an upload could silently feed
malformed data into the detector, so these are the tests that stop that regressing.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_ohlcv, load_ohlcv_bytes
from tests.conftest import make_ohlcv


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """An un-canonicalised CSV-shaped frame (naive timestamps, title-case columns)."""
    df = make_ohlcv(n=400)
    df = df.rename(columns=str.title)  # Open / High / Low / Close / Volume
    df.index.name = "Timestamp"
    out = df.reset_index()
    out["Timestamp"] = out["Timestamp"].dt.tz_localize(None)
    return out


def test_upload_matches_disk_path(tmp_path, raw):
    """The same bytes on disk and in memory must produce an identical frame."""
    csv_path = tmp_path / "btc.csv"
    raw.to_csv(csv_path, index=False)

    on_disk, disk_report = load_ohlcv(str(csv_path), None)
    uploaded, upload_report = load_ohlcv_bytes(csv_path.read_bytes(), "btc.csv", None)

    pd.testing.assert_frame_equal(on_disk, uploaded)
    assert upload_report.n_rows_loaded == disk_report.n_rows_loaded
    assert upload_report.n_rows_raw == disk_report.n_rows_raw
    assert upload_report.inferred_freq == disk_report.inferred_freq


def test_parquet_upload_matches_csv_upload(raw):
    """Parquet and CSV uploads of the same data must agree."""
    buffer = io.BytesIO()
    raw.to_parquet(buffer, index=False)

    from_csv, _ = load_ohlcv_bytes(raw.to_csv(index=False).encode(), "btc.csv", None)
    from_parquet, report = load_ohlcv_bytes(buffer.getvalue(), "btc.parquet", None)

    pd.testing.assert_frame_equal(from_csv, from_parquet)
    assert report.file_format == "parquet"
    assert report.source_path == "btc.parquet"


def test_upload_normalises_columns_and_timezone(raw):
    """Title-case columns and naive timestamps are canonicalised, not rejected."""
    frame, report = load_ohlcv_bytes(raw.to_csv(index=False).encode(), "binance.csv", None)

    assert list(frame.columns[:5]) == ["open", "high", "low", "close", "volume"]
    assert frame.index.tz is not None
    assert str(frame.index.tz) == "UTC"
    assert frame.index.is_monotonic_increasing
    assert not frame.index.duplicated().any()
    assert report.timezone_normalised


def test_upload_window_still_applies(raw):
    """A start/end window passed to an upload clips it exactly as it would on disk."""
    frame, report = load_ohlcv_bytes(
        raw.to_csv(index=False).encode(), "btc.csv", None,
        start="2024-01-02", end="2024-01-04",
    )

    assert frame.index[0] >= pd.Timestamp("2024-01-02", tz="UTC")
    assert frame.index[-1] < pd.Timestamp("2024-01-04", tz="UTC")
    assert report.n_rows_dropped_outside_window > 0


@pytest.mark.parametrize(
    "name, payload, expected",
    [
        ("notes.csv", b"alpha,beta\n1,2\n", "Missing required OHLCV columns"),
        ("archive.zip", b"PK\x03\x04nope", ".csv or .parquet"),
        ("noext", b"open,high,low,close,volume\n", "no extension"),
    ],
)
def test_bad_uploads_fail_loudly(name, payload, expected):
    """A malformed upload must raise a clear error, never degrade to a partial frame."""
    with pytest.raises((KeyError, ValueError)) as err:
        load_ohlcv_bytes(payload, name, None)
    assert expected in str(err.value)


def test_epoch_millisecond_upload_is_detected():
    """Millisecond epochs are auto-detected, matching disk behaviour."""
    idx = pd.date_range("2024-01-01", periods=10, freq="15min", tz="UTC", name="timestamp")
    frame = pd.DataFrame(
        {
            "open": np.linspace(100, 110, 10),
            "high": np.linspace(101, 111, 10),
            "low": np.linspace(99, 109, 10),
            "close": np.linspace(100.5, 110.5, 10),
            "volume": np.full(10, 5.0),
        },
        index=idx,
    )
    raw = frame.reset_index()
    # Built via .timestamp()*1000 rather than integer casting: pandas 3 stores
    # datetimes at microsecond resolution, so the nanosecond arithmetic differs.
    raw["timestamp"] = raw["timestamp"].map(lambda t: int(t.timestamp() * 1000))

    out, report = load_ohlcv_bytes(raw.to_csv(index=False).encode(), "ms.csv", None)

    assert report.epoch_unit == "ms"
    assert out.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert out["close"].iloc[0] == pytest.approx(100.5)
