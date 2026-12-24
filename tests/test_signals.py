"""Offline tests for the shared direction-consensus logic.

No network, model fit or Streamlit runtime is needed here: these pin the mapping and
dedupe rules that both the Signals page and the hourly job depend on.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.signals import (
    direction_from_regime_key,
    evaluate_agreement,
    normalize_trend_direction,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "hourly_signals.py"


@pytest.fixture(scope="module")
def hourly():
    spec = importlib.util.spec_from_file_location("hourly_signals_under_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_regime_keys_map_to_directions():
    assert direction_from_regime_key("BULL") == "BULL"
    assert direction_from_regime_key("bear") == "BEAR"
    assert direction_from_regime_key("SIDEWAYS") == "SIDEWAYS"
    assert direction_from_regime_key("HIGH_VOL") == "SIDEWAYS"
    assert direction_from_regime_key("LOW_VOL") == "SIDEWAYS"
    assert direction_from_regime_key("unknown") is None
    assert direction_from_regime_key(None) is None


def test_trend_neutral_maps_to_sideways():
    assert normalize_trend_direction("BULL") == "BULL"
    assert normalize_trend_direction("bear") == "BEAR"
    assert normalize_trend_direction("NEUTRAL") == "SIDEWAYS"
    assert normalize_trend_direction("ranging") == "SIDEWAYS"
    assert normalize_trend_direction("unknown") is None


def test_all_agree_bull():
    result = evaluate_agreement(
        {"regime_key": "BULL", "regime_probability": 0.71},
        {"current_regime_key": "BULL", "bars_used": 3000},
        {"trend_direction": "BULL", "trend_score": 1.2},
    )
    assert result["all_agree"] is True
    assert result["agreement"] is True
    assert result["status"] == "AGREE"
    assert result["direction"] == "BULL"
    assert result["directions"] == {"hmm": "BULL", "hsmm": "BULL", "trend": "BULL"}


def test_neutral_trend_does_not_confirm_bull():
    result = evaluate_agreement(
        {"regime_key": "BULL"},
        {"current_regime_key": "BULL"},
        {"trend_direction": "NEUTRAL"},
    )
    assert result["directions"]["trend"] == "SIDEWAYS"
    assert result["all_agree"] is False
    assert result["status"] == "NO AGREE"
    assert result["direction"] is None


@pytest.mark.parametrize("key", ["HIGH_VOL", "LOW_VOL"])
def test_volatility_regimes_map_to_sideways_agreement(key):
    result = evaluate_agreement(
        {"regime_key": key},
        {"current_regime": key},
        {"trend_direction": "SIDEWAYS"},
    )
    assert result["all_agree"] is True
    assert result["direction"] == "SIDEWAYS"


def test_missing_component_prevents_agreement():
    result = evaluate_agreement({"regime_key": "BULL"}, {}, {"trend_direction": "BULL"})
    assert result["available"] == {"hmm": True, "hsmm": False, "trend": True}
    assert result["all_agree"] is False
    assert "hsmm" in result["reason"]

    disabled = evaluate_agreement(
        {"regime_key": "BULL", "available": False},
        {"current_regime_key": "BULL"},
        {"trend_direction": "BULL"},
    )
    assert disabled["all_agree"] is False


def test_notification_when_models_agree(hourly):
    bull = evaluate_agreement(
        {"regime_key": "BULL"},
        {"current_regime_key": "BULL"},
        {"trend_direction": "BULL"},
    )
    bear = evaluate_agreement(
        {"regime_key": "BEAR"},
        {"current_regime_key": "BEAR"},
        {"trend_direction": "BEAR"},
    )
    no_agree = evaluate_agreement(
        {"regime_key": "BULL"},
        {"current_regime_key": "BEAR"},
        {"trend_direction": "BULL"},
    )

    assert hourly.notification_due({}, bull) is True
    # Same agreement on a later hourly run should still notify.
    standing = {
        "last_agreement": {"all_agree": True, "direction": "BULL"},
        "last_notified": {"signature": "BULL", "sent": True},
    }
    assert hourly.notification_due(standing, bull) is True
    assert hourly.notification_due(standing, bear) is True
    assert hourly.notification_due(standing, no_agree) is False
    after_disagreement = {
        "last_agreement": {"all_agree": False, "direction": None},
        "last_notified": {"signature": "BULL", "sent": True},
    }
    assert hourly.notification_due(after_disagreement, bull) is True


def test_telegram_accepts_chat_id_lists_and_groups(hourly, monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "364359496")
    monkeypatch.setenv("TELEGRAM_CHAT_IDS", "-1001234567890, 364359496")
    monkeypatch.setenv("TELEGRAM_CONFIG_PATH", str(tmp_path / "missing.json"))

    token, chat_ids = hourly._telegram_credentials()
    assert token == "test-token"
    assert chat_ids == ["-1001234567890", "364359496"]


def test_telegram_config_can_store_chat_id_list(hourly, monkeypatch, tmp_path):
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_IDS", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    cfg = tmp_path / "telegram.json"
    cfg.write_text(
        json.dumps(
            {
                "TELEGRAM_BOT_TOKEN": "cfg-token",
                "TELEGRAM_CHAT_ID": "364359496",
                "TELEGRAM_CHAT_IDS": ["-1001234567890"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TELEGRAM_CONFIG_PATH", str(cfg))

    token, chat_ids = hourly._telegram_credentials()
    assert token == "cfg-token"
    assert chat_ids == ["-1001234567890", "364359496"]


def test_provenance_meta_yields_relay_template(hourly, tmp_path):
    data = tmp_path / "sincestart.parquet"
    data.touch()
    source = (
        "https://relay.example/api/fetch?url="
        "https%3A%2F%2Ffapi.binance.com%2Ffapi%2Fv1%2Fklines"
    )
    meta = data.with_suffix(data.suffix + ".meta.json")
    meta.write_text(json.dumps({"source": source, "market": "futures"}), encoding="utf-8")

    assert hourly.url_template_from_provenance(data) == (
        "https://relay.example/api/fetch?url={urlencoded}"
    )
