from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _frame(rows: int = 3, start: str = "2026-12-16 10:00") -> pd.DataFrame:
    stamps = pd.date_range(start, periods=rows, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [100.0 + i for i in range(rows)],
            "high": [101.0 + i for i in range(rows)],
            "low": [99.0 + i for i in range(rows)],
            "close": [100.5 + i for i in range(rows)],
            "volume": [10.0 + i for i in range(rows)],
        }
    )


def _write_manifest(path: Path, parquet: Path, rows: int, last: str) -> dict:
    payload = {
        "dataset": "BTCUSDT",
        "timeframe": "15m",
        "file": parquet.as_posix(),
        "version": f"btcusdt-15m-{rows}",
        "sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
        "updated_at": "2026-12-16T15:00:00+00:00",
        "latest_candle": last,
        "latest_completed_candle": last,
        "rows": rows,
        "columns": ["timestamp", "open", "high", "low", "close", "volume"],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_manifest_generation_and_checksum_match(tmp_path):
    from scripts.dataset_manifest import build_manifest, sha256_file, validate_dataset

    parquet = tmp_path / "sincestart.parquet"
    _frame().to_parquet(parquet, index=False)
    stats = validate_dataset(parquet, "15m")
    manifest = build_manifest(parquet, stats, symbol="BTCUSDT", timeframe="15m")

    assert manifest["rows"] == 3
    assert manifest["latest_candle"] == "2026-12-16T10:30:00+00:00"
    assert manifest["sha256"] == sha256_file(parquet)
    assert manifest["version"].startswith("btcusdt-15m-")




def test_verify_dataset_rejects_corrupt_parquet_when_checksum_mismatch(tmp_path, monkeypatch):
    import app.streamlit_app as app

    parquet = tmp_path / "sincestart.parquet"
    parquet.write_bytes(b"not a parquet")
    manifest_path = tmp_path / "dataset_manifest.json"
    manifest = {
        "dataset": "BTCUSDT",
        "timeframe": "15m",
        "file": parquet.as_posix(),
        "version": "v",
        "sha256": "0" * 64,
        "updated_at": "2026-12-16T15:00:00+00:00",
        "latest_candle": "2026-12-16T10:30:00+00:00",
        "latest_completed_candle": "2026-12-16T10:30:00+00:00",
        "rows": 1,
        "columns": ["timestamp", "open", "high", "low", "close", "volume"],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(app, "DATASET_MANIFEST_PATH", manifest_path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        app.verify_dataset_against_manifest(str(parquet), manifest)
def test_verify_dataset_self_heals_stale_manifest_checksum(tmp_path, monkeypatch):
    import app.streamlit_app as app

    parquet = tmp_path / "sincestart.parquet"
    _frame().to_parquet(parquet, index=False)
    manifest_path = tmp_path / "dataset_manifest.json"
    manifest = _write_manifest(manifest_path, parquet, 3, "2026-12-16T10:30:00+00:00")
    bad = dict(manifest)
    bad["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(bad), encoding="utf-8")

    monkeypatch.setattr(app, "DATASET_MANIFEST_PATH", manifest_path)
    status = app.verify_dataset_against_manifest(str(parquet), bad)
    assert status["checksum_ok"] is True
    assert status["manifest_refreshed"] is True
    refreshed = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert refreshed["sha256"] == app._sha256_file(parquet)
    assert refreshed["rows"] == 3


def test_load_dataset_cache_invalidates_when_manifest_checksum_changes(tmp_path, monkeypatch):
    import app.streamlit_app as app

    parquet = tmp_path / "sincestart.parquet"
    _frame(rows=3).to_parquet(parquet, index=False)
    manifest_path = tmp_path / "dataset_manifest.json"
    manifest = _write_manifest(manifest_path, parquet, 3, "2026-12-16T10:30:00+00:00")
    monkeypatch.setattr(app, "DATASET_MANIFEST_PATH", manifest_path)

    app.load_dataset.clear()
    sig1 = app.dataset_signature(str(parquet), manifest)
    first = app.load_dataset(str(parquet), None, "", sig1)
    assert len(first) == 3

    # Simulate GitHub Actions updating parquet + manifest.
    _frame(rows=4).to_parquet(parquet, index=False)
    manifest2 = _write_manifest(manifest_path, parquet, 4, "2026-12-16T10:45:00+00:00")
    sig2 = app.dataset_signature(str(parquet), manifest2)
    assert sig2 != sig1

    second = app.load_dataset(str(parquet), None, "", sig2)
    assert len(second) == 4
    assert second.index.max() == pd.Timestamp("2026-12-16 10:45:00+00:00")

    # Same signature returns same data (cache hit path).
    again = app.load_dataset(str(parquet), None, "", sig2)
    pd.testing.assert_frame_equal(again, second)


def test_validation_rejects_duplicate_timestamps_before_commit(tmp_path):
    from scripts.dataset_manifest import DatasetValidationError, validate_dataset

    parquet = tmp_path / "bad.parquet"
    frame = _frame(rows=3)
    frame.loc[2, "timestamp"] = frame.loc[0, "timestamp"]
    frame.to_parquet(parquet, index=False)
    with pytest.raises(DatasetValidationError, match="duplicate timestamp"):
        validate_dataset(parquet, "15m")


def test_missing_manifest_still_loads_local_file(tmp_path, monkeypatch):
    import app.streamlit_app as app

    parquet = tmp_path / "sincestart.parquet"
    _frame(rows=2).to_parquet(parquet, index=False)
    monkeypatch.setattr(app, "DATASET_MANIFEST_PATH", tmp_path / "missing.json")
    app.load_dataset.clear()
    sig = app.dataset_signature(str(parquet), None)
    frame = app.load_dataset(str(parquet), None, "", sig)
    assert len(frame) == 2

def test_corrupted_parquet_is_rejected(tmp_path, monkeypatch):
    import app.streamlit_app as app

    parquet = tmp_path / "bad.parquet"
    parquet.write_bytes(b"not parquet")
    monkeypatch.setattr(app, "DATASET_MANIFEST_PATH", tmp_path / "missing.json")
    app.load_dataset.clear()
    sig = app.dataset_signature(str(parquet), None)
    with pytest.raises(Exception):
        app.load_dataset(str(parquet), None, "", sig)


def test_canonical_loader_used_for_app_data_path_reads():
    source = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    # load_ohlcv_bytes is used for upload validation only; load_ohlcv is only inside load_dataset.
    assert source.count("load_ohlcv(") == 1
    assert "frame, _ = load_ohlcv(str(p), cfg)" in source
    assert "def load_dataset(" in source
