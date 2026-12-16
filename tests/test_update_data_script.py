"""Tests for the GitHub Actions data updater entry point."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "update_data_from_binance.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("update_data_from_binance", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_updater_fetchs_a_two_day_tail_from_futures(monkeypatch, capsys):
    module = _load_module()
    captured = {}

    def fake_update(client, target, **kwargs):
        captured["target"] = target
        captured["kwargs"] = kwargs
        result = type("Result", (), {})()
        result.summary = lambda: "summary"
        result.last = pd.Timestamp("2026-12-16 12:15", tz="UTC")
        result.rows_written = 3
        return result

    monkeypatch.setattr(module, "BinanceKlinesClient", FakeClient)
    monkeypatch.setattr(module, "update_local_file", fake_update)
    monkeypatch.setenv("QUANTNET_DATA_FILE", "data/sincestart.parquet")
    monkeypatch.setenv("QUANTNET_LOOKBACK_DAYS", "2")
    monkeypatch.delenv("BINANCE_FUTURES_BASE_URL", raising=False)
    monkeypatch.delenv("BINANCE_PROXY_URL_TEMPLATE", raising=False)

    module.main()

    assert captured["target"] == ROOT / "data" / "sincestart.parquet"
    assert captured["kwargs"]["lookback_days"] == 2
    assert captured["kwargs"]["drop_incomplete"] is True
    out = capsys.readouterr().out
    assert "summary" in out
    assert "2026-12-16 12:15:00 UTC" in out


def test_updater_rejects_a_proxy_template_without_a_placeholder(monkeypatch):
    module = _load_module()
    monkeypatch.setenv("BINANCE_PROXY_URL_TEMPLATE", "https://proxy.test/no-placeholder")

    try:
        module.main()
    except SystemExit as exc:
        assert "{url}" in str(exc)
    else:
        raise AssertionError("a template without a placeholder must be rejected")
