"""Tests for the GitHub Actions data updater and its manifest/validation helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "update_data_from_binance.py"
FINALIZE = ROOT / "scripts" / "finalize_dataset_manifest.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_module():
    return _load(SCRIPT, "update_data_from_binance")


def _frame(rows: int = 3) -> pd.DataFrame:
    stamps = pd.date_range("2026-12-16 10:00", periods=rows, freq="15min", tz="UTC")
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


def _prepare(monkeypatch, tmp_path: Path):
    module = _load_module()
    data = tmp_path / "sincestart.parquet"
    manifest = tmp_path / "dataset_manifest.json"
    _frame().to_parquet(data, index=False)
    monkeypatch.setenv("QUANTNET_DATA_FILE", str(data))
    monkeypatch.setenv("QUANTNET_LOOKBACK_DAYS", "2")
    monkeypatch.delenv("BINANCE_FUTURES_BASE_URL", raising=False)
    monkeypatch.delenv("BINANCE_PROXY_URL_TEMPLATE", raising=False)
    monkeypatch.setattr(module, "MANIFEST_PATH", str(manifest))
    return module, data, manifest


def test_updater_fetches_a_two_day_tail_from_futures(monkeypatch, capsys, tmp_path):
    module, data, manifest = _prepare(monkeypatch, tmp_path)

    captured = {}

    def fake_update(client, target, **kwargs):
        captured["target"] = target
        captured["kwargs"] = kwargs
        frame = pd.read_parquet(target)
        new_row = {
            "timestamp": [frame["timestamp"].max() + pd.Timedelta(minutes=15)],
            "open": [103.0],
            "high": [104.0],
            "low": [102.0],
            "close": [103.5],
            "volume": [13.0],
        }
        pd.concat([frame, pd.DataFrame(new_row)], ignore_index=True).to_parquet(target, index=False)
        return SimpleNamespace(
            summary=lambda: "summary",
            last=new_row["timestamp"][0],
            rows_written=1,
            duplicates_removed=0,
        )

    monkeypatch.setattr(module, "BinanceKlinesClient", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(module, "update_local_file", fake_update)

    module.main()

    out = capsys.readouterr().out
    assert captured["target"] != data
    assert captured["kwargs"]["lookback_days"] == 2
    assert captured["kwargs"]["drop_incomplete"] is True
    assert "summary" in out
    assert "2026-12-16 10:45:00 UTC" in out
    assert "Downloaded candle count: 1" in out
    assert "Previous dataset row count: 3" in out
    assert "Updated dataset row count: 4" in out
    assert "Parquet validation result: passed" in out
    assert "SHA256 checksum:" in out

    final = pd.read_parquet(data)
    assert len(final) == 4
    record = json.loads(manifest.read_text())
    assert record["rows"] == 4
    assert record["dataset"] == "BTCUSDT"
    assert record["timeframe"] == "15m"
    assert record["latest_candle"] == "2026-12-16T10:45:00+00:00"
    assert record["columns"] == ["timestamp", "open", "high", "low", "close", "volume"]
    assert record["version"] == module.PENDING_VERSION
    assert record["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()


def test_invalid_candidate_preserves_last_known_good_dataset(monkeypatch, capsys, tmp_path):
    module, data, manifest = _prepare(monkeypatch, tmp_path)
    before = data.read_bytes()

    def fake_update(client, target, **kwargs):
        Path(target).write_bytes(b"this is not a parquet file")
        return SimpleNamespace(
            summary=lambda: "summary",
            last=None,
            rows_written=1,
            duplicates_removed=0,
        )

    monkeypatch.setattr(module, "BinanceKlinesClient", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(module, "update_local_file", fake_update)

    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 1
    assert data.read_bytes() == before
    assert not manifest.exists()
    err = capsys.readouterr().err
    assert "Last known good dataset preserved" in err


def test_geo_blocked_rest_falls_back_to_vision(monkeypatch, capsys, tmp_path):
    module, data, manifest = _prepare(monkeypatch, tmp_path)

    from src.market_data import GeoBlockedError

    calls = []

    def fake_update(client, target, **kwargs):
        calls.append(client)
        if len(calls) == 1:
            raise GeoBlockedError("HTTP 451")
        frame = pd.read_parquet(target)
        extra = frame.iloc[[-1]].copy()
        extra["timestamp"] = [frame["timestamp"].max() + pd.Timedelta(minutes=15)]
        pd.concat([frame, extra], ignore_index=True).to_parquet(target, index=False)
        return SimpleNamespace(
            summary=lambda: "vision summary",
            last=extra["timestamp"].iloc[0],
            rows_written=1,
            duplicates_removed=0,
        )

    monkeypatch.setattr(module, "BinanceKlinesClient", lambda **kwargs: SimpleNamespace(source="rest"))
    monkeypatch.setattr(module, "BinanceVisionClient", lambda **kwargs: SimpleNamespace(source="vision"))
    monkeypatch.setattr(module, "update_local_file", fake_update)

    module.main()

    out = capsys.readouterr().out
    assert calls[0].source == "rest"
    assert calls[1].source == "vision"
    assert "Data source used: Binance Vision archive" in out
    assert len(pd.read_parquet(data)) == 4


def test_updater_rejects_a_proxy_template_without_a_placeholder(monkeypatch):
    module = _load_module()
    monkeypatch.setenv("BINANCE_PROXY_URL_TEMPLATE", "https://proxy.test/no-placeholder")

    with pytest.raises(SystemExit) as exc:
        module.main()
    assert "{url}" in str(exc.value)


def test_finalize_sets_commit_sha_and_verifies_checksum(tmp_path, monkeypatch):
    data = tmp_path / "sincestart.parquet"
    _frame().to_parquet(data, index=False)
    manifest = tmp_path / "dataset_manifest.json"
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    manifest.write_text(
        json.dumps(
            {
                "dataset": "BTCUSDT",
                "timeframe": "15m",
                "file": str(data),
                "version": "PENDING_COMMIT_SHA",
                "sha256": sha,
                "updated_at": "2026-01-01T00:00:00+00:00",
                "latest_candle": "2026-12-16T10:30:00+00:00",
                "rows": 3,
                "columns": ["timestamp", "open", "high", "low", "close", "volume"],
            }
        )
    )

    module = _load(FINALIZE, "finalize_dataset_manifest")
    monkeypatch.setattr(module, "read_manifest", lambda: json.loads(manifest.read_text()))
    monkeypatch.setattr(module, "write_manifest", lambda payload: manifest.write_text(json.dumps(payload)))
    monkeypatch.setattr(sys, "argv", ["finalize", "--version", "a" * 40])

    module.main()
    assert json.loads(manifest.read_text())["version"] == "a" * 40


def test_validation_rejects_duplicates_and_bad_ohlcv(tmp_path):
    module = _load(ROOT / "scripts" / "dataset_manifest.py", "dataset_manifest")
    bad = tmp_path / "bad.parquet"
    frame = _frame()
    frame.loc[1, "high"] = frame.loc[1, "low"] - 1
    frame.to_parquet(bad, index=False)

    with pytest.raises(module.DatasetValidationError) as exc:
        module.validate_dataset(bad, "15m")
    assert "high < low" in str(exc.value)

    others = _frame()
    others.iloc[-1, others.columns.get_loc("timestamp")] = others.iloc[0]["timestamp"]
    others.to_parquet(bad, index=False)
    with pytest.raises(module.DatasetValidationError) as exc:
        module.validate_dataset(bad, "15m")
    assert "duplicate timestamp" in str(exc.value)


def test_manifest_is_current_checks_checksum_and_version(tmp_path):
    module = _load(ROOT / "scripts" / "dataset_manifest.py", "dataset_manifest")
    data = tmp_path / "sincestart.parquet"
    _frame().to_parquet(data, index=False)
    stats = module.validate_dataset(data, "15m")
    expected = module.build_manifest(data, stats, symbol="BTCUSDT", timeframe="15m")

    assert not module.manifest_is_current({**expected, "version": "PENDING_COMMIT_SHA"}, expected)
    assert not module.manifest_is_current({**expected, "sha256": "0" * 64}, expected)
    assert module.manifest_is_current({**expected, "version": "b" * 40}, expected)
