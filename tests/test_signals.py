"""Offline tests for the shared direction-consensus logic.

No network, model fit or Streamlit runtime is needed here: these pin the mapping and
dedupe rules that both the Signals page and the hourly job depend on.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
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


def test_notification_message_includes_6h_volatility_and_dollar_move(hourly):
    agreement = evaluate_agreement(
        {"regime_key": "BULL"},
        {"current_regime_key": "BULL"},
        {"trend_direction": "BULL"},
    )
    volatility = {
        "horizon": "6h",
        "model_id": "garch",
        "model_label": "GARCH(1,1)",
        "forecast_volatility": 0.014693457649923816,
        "origin_close": 51050.7,
        "expected_move": 750.1112984489657,
    }
    message = hourly._notification_message(
        agreement, "2026-12-31 11:45:00+00:00", volatility=volatility
    )
    lines = message.splitlines()
    assert "Volatility (6h, GARCH(1,1)): 1.469% | 1-sigma move: $750.11" in lines
    assert lines[-1] == "Consensus display only; not financial advice."


def test_notification_volatility_uses_latest_garch_6h_at_or_before_as_of(
    hourly, monkeypatch, tmp_path
):
    monkeypatch.setenv("QUANTNET_VOLATILITY_DIR", str(tmp_path))
    rows = [
        {
            "model_id": "har_rv",
            "model_label": "HAR-RV",
            "origin_timestamp": pd.Timestamp("2026-12-31 11:45:00", tz="UTC"),
            "horizon_label": "6h",
            "horizon_bars": 24,
            "forecast_volatility": 0.01914,
        },
        {
            "model_id": "garch",
            "model_label": "GARCH(1,1)",
            "origin_timestamp": pd.Timestamp("2026-12-31 11:45:00", tz="UTC"),
            "horizon_label": "4h",
            "horizon_bars": 16,
            "forecast_volatility": 0.01185,
        },
        {
            "model_id": "garch",
            "model_label": "GARCH(1,1)",
            "origin_timestamp": pd.Timestamp("2026-12-31 11:45:00", tz="UTC"),
            "horizon_label": "6h",
            "horizon_bars": 24,
            "forecast_volatility": 0.014693457649923816,
        },
        {
            "model_id": "garch",
            "model_label": "GARCH(1,1)",
            "origin_timestamp": pd.Timestamp("2026-12-31 12:45:00", tz="UTC"),
            "horizon_label": "6h",
            "horizon_bars": 24,
            "forecast_volatility": 0.02,
        },
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "ledger.parquet", index=False)
    ohlcv = pd.DataFrame(
        {"close": [51050.7, 52000.0]},
        index=pd.to_datetime(
            ["2026-12-31 11:45:00", "2026-12-31 12:45:00"], utc=True
        ),
    )
    result = hourly.notification_volatility(
        hourly.load_config(), ohlcv, "2026-12-31 11:45:00+00:00"
    )
    assert result is not None
    assert result["horizon"] == "6h"
    assert result["model_id"] == "garch"
    assert result["origin"] == "2026-12-31T11:45:00+00:00"
    assert result["origin_close"] == pytest.approx(51050.7)
    assert result["expected_move"] == pytest.approx(750.1112984)
    line = hourly._volatility_line(result)
    assert line == "Volatility (6h, GARCH(1,1)): 1.469% | 1-sigma move: $750.11"


def test_notification_volatility_is_optional_when_ledger_missing(
    hourly, monkeypatch, tmp_path
):
    monkeypatch.setenv("QUANTNET_VOLATILITY_DIR", str(tmp_path / "missing"))
    assert hourly.notification_volatility(hourly.load_config(), None, None) is None
    assert hourly._volatility_line(None) == "Volatility: N/A"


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


def _sample_liquidity_snapshot():
    return {
        "captured_at": "2027-01-01T06:00:00+00:00",
        "available": True,
        "mid_price": 49382.95,
        "spread_bps": 0.02,
        "book": {
            "depth_bps": 25,
            "bid_notional": 12_400_000.0,
            "ask_notional": 10_800_000.0,
            "imbalance": -0.0688,
        },
        "walls": {
            "ask": [
                {"center": 49500.0, "notional_usdt": 5_360_000.0},
                {"center": 49450.0, "notional_usdt": 875_000.0},
            ],
            "bid": [
                {"center": 49340.0, "notional_usdt": 1_250_000.0},
                {"center": 49266.0, "notional_usdt": 676_000.0},
            ],
        },
        "order_blocks": {
            "supply": [
                {
                    "side": "ask",
                    "low": 49484.0,
                    "high": 49500.0,
                    "center": 49498.0,
                    "notional_usdt": 5_360_000.0,
                    "distance_pct": 0.2,
                }
            ],
            "demand": [
                {
                    "side": "bid",
                    "low": 49327.0,
                    "high": 49351.0,
                    "center": 49340.0,
                    "notional_usdt": 2_000_000.0,
                    "distance_pct": 0.06,
                }
            ],
        },
        "flow": {
            "trade_count": 4000,
            "coverage_seconds": 900.0,
            "buy_notional": 18_200_000.0,
            "sell_notional": 24_500_000.0,
            "net_taker_notional": -6_300_000.0,
            "large_threshold_usdt": 100_000.0,
            "large_buy_count": 14,
            "large_sell_count": 21,
            "large_buy_notional": 3_100_000.0,
            "large_sell_notional": 5_800_000.0,
            "largest_prints": [
                {
                    "side": "sell",
                    "notional_usdt": 360_000.0,
                    "price": 49352.5,
                },
                {
                    "side": "buy",
                    "notional_usdt": 250_000.0,
                    "price": 49340.0,
                },
            ],
        },
        "derivatives": {
            "open_interest": 115_699.619,
            "funding_rate": 0.0001,
            "mark_price": 49354.58,
        },
        "options": {"flow_window_minutes": 15},
    }


def test_liquidity_lines_and_notification_message(hourly):
    agreement = evaluate_agreement(
        {"regime_key": "BEAR"},
        {"current_regime_key": "BEAR"},
        {"trend_direction": "BEAR"},
    )
    volatility = {
        "horizon": "6h",
        "model_label": "GARCH(1,1)",
        "forecast_volatility": 0.014693457649923816,
        "origin_close": 51050.7,
        "expected_move": 750.1112984489657,
    }
    liquidity = _sample_liquidity_snapshot()
    lines = hourly._liquidity_lines(liquidity)
    assert lines[0] == "Liquidity snapshot @ 2027-01-01 06:00 UTC:"
    assert any(
        line.startswith("Book (25bps): bid $12.40M / ask $10.80M | imbalance -6.9% (ask-heavy)")
        for line in lines
    )
    assert any("Walls: ask 49,500 ($5.36M), 49,450 ($875.0k)" in line for line in lines)
    assert any("Flow (15m): buy $18.20M / sell $24.50M | net -$6.30M" in line for line in lines)
    assert any(
        "Large prints (15m, >= $100.0k): 14 buys $3.10M / 21 sells $5.80M" in line
        for line in lines
    )
    assert any(
        "Largest prints: SELL $360.0k @ 49,352.5 | BUY $250.0k @ 49,340" in line
        for line in lines
    )
    assert any("OI 115.7k BTC | Funding 0.0100% | Mark 49,354.6" in line for line in lines)
    assert any(
        "Zones: supply 49,484-49,500 ($5.36M) | demand 49,327-49,351 ($2.00M)" in line
        for line in lines
    )

    message = hourly._notification_message(
        agreement,
        "2027-01-01 05:45:00+00:00",
        volatility=volatility,
        liquidity=liquidity,
    )
    message_lines = message.splitlines()
    assert "Liquidity snapshot @ 2027-01-01 06:00 UTC:" in message_lines
    assert message_lines[-1] == "Consensus display only; not financial advice."
    assert hourly._liquidity_lines(None) == ["Liquidity: N/A"]
    assert hourly._liquidity_lines({"available": False}) == ["Liquidity: N/A"]


def test_trade_setup_bull_uses_vol_tp_and_demand_stop(hourly):
    agreement = evaluate_agreement(
        {"regime_key": "BULL"},
        {"current_regime_key": "BULL"},
        {"trend_direction": "BULL"},
    )
    volatility = {"horizon": "6h", "forecast_volatility": 0.014693457649923816}
    liquidity = _sample_liquidity_snapshot()
    setup = hourly._trade_setup(
        agreement,
        100.0,
        volatility,
        {
            "mid_price": 100.0,
            "flow": {
                "buy_notional": 20_000_000.0,
                "sell_notional": 15_000_000.0,
                "net_taker_notional": 5_000_000.0,
                "coverage_seconds": 900.0,
            },
            "order_blocks": {
                "demand": [
                    {
                        "side": "bid",
                        "low": 98.0,
                        "high": 99.0,
                        "center": 98.5,
                        "notional_usdt": 2_000_000.0,
                        "distance_pct": 1.0,
                    }
                ],
                "supply": [
                    {
                        "side": "ask",
                        "low": 102.0,
                        "high": 103.0,
                        "center": 102.5,
                        "notional_usdt": 5_000_000.0,
                        "distance_pct": 2.0,
                    }
                ],
            },
        },
        stop_buffer_pct=0.10,
    )
    assert setup["action"] == "ENTER_LONG"
    assert setup["flow_confirmation"]["passed"] is True
    assert setup["flow_confirmation"]["reason"] == "ok"
    assert setup["entry_reference"] == pytest.approx(100.0)
    assert setup["take_profit"] == pytest.approx(101.46934576499238)
    assert setup["stop_loss"]["side"] == "below_demand"
    assert setup["stop_loss"]["price"] == pytest.approx(97.902)
    assert setup["risk_reward_ratio"] == pytest.approx(
        (100 * 0.014693457649923816) / (100 - 97.902)
    )
    assert setup["candidate_stop_losses"][0]["zone"]["low"] == 98.0

    # A demand zone above the entry is not a valid long stop zone.
    bad = hourly._trade_setup(
        agreement,
        100.0,
        volatility,
        {
            "flow": {"net_taker_notional": 5_000_000.0},
            "order_blocks": {
                "demand": [
                    {
                        "side": "bid",
                        "low": 101.0,
                        "high": 102.0,
                        "center": 101.5,
                        "notional_usdt": 1_000_000.0,
                        "distance_pct": 1.0,
                    }
                ],
                "supply": [],
            },
        },
    )
    assert bad["stop_loss"] is None


def test_trade_setup_bear_uses_vol_tp_and_supply_stop(hourly):
    agreement = evaluate_agreement(
        {"regime_key": "BEAR"},
        {"current_regime_key": "BEAR"},
        {"trend_direction": "BEAR"},
    )
    volatility = {"horizon": "6h", "forecast_volatility": 0.014693457649923816}
    setup = hourly._trade_setup(
        agreement,
        100.0,
        volatility,
        {
            "flow": {
                "buy_notional": 15_000_000.0,
                "sell_notional": 21_300_000.0,
                "net_taker_notional": -6_300_000.0,
                "coverage_seconds": 900.0,
            },
            "order_blocks": {
                "supply": [
                    {
                        "side": "ask",
                        "low": 102.0,
                        "high": 103.0,
                        "center": 102.5,
                        "notional_usdt": 5_000_000.0,
                        "distance_pct": 2.0,
                    }
                ],
                "demand": [],
            },
        },
        stop_buffer_pct=0.10,
    )
    assert setup["action"] == "ENTER_SHORT"
    assert setup["flow_confirmation"]["passed"] is True
    assert setup["flow_confirmation"]["reason"] == "ok"
    assert setup["take_profit"] == pytest.approx(98.53065423500762)
    assert setup["stop_loss"]["side"] == "above_supply"
    assert setup["stop_loss"]["price"] == pytest.approx(103.103)
    assert setup["risk_reward_ratio"] == pytest.approx(
        (100 * 0.014693457649923816) / (103.103 - 100)
    )


@pytest.mark.parametrize(
    "direction,flow_net,reason",
    [
        ("BEAR", 16_820_000.0, "flow_conflict"),
        ("BULL", -6_300_000.0, "flow_conflict"),
        ("BULL", 0.0, "flow_neutral"),
        ("BULL", None, "missing_flow"),
    ],
)
def test_trade_setup_requires_flow_confirmation(hourly, direction, flow_net, reason):
    agreement = evaluate_agreement(
        {"regime_key": direction},
        {"current_regime_key": direction},
        {"trend_direction": direction},
    )
    liquidity = {
        "flow": (
            {"net_taker_notional": flow_net} if flow_net is not None else {}
        ),
        "order_blocks": {
            "supply": [
                {
                    "side": "ask",
                    "low": 102.0,
                    "high": 103.0,
                    "center": 102.5,
                    "notional_usdt": 5_000_000.0,
                    "distance_pct": 2.0,
                }
            ],
            "demand": [
                {
                    "side": "bid",
                    "low": 98.0,
                    "high": 99.0,
                    "center": 98.5,
                    "notional_usdt": 2_000_000.0,
                    "distance_pct": 1.0,
                }
            ],
        },
    }
    setup = hourly._trade_setup(
        agreement,
        100.0,
        {"horizon": "6h", "forecast_volatility": 0.02},
        liquidity,
    )
    assert setup["action"] == "NO_TRADE"
    assert setup["skip_reason"] == reason
    assert setup["flow_confirmation"]["passed"] is False
    assert setup["flow_confirmation"]["reason"] == reason


def test_trade_setup_sideways_is_no_trade(hourly):
    agreement = evaluate_agreement(
        {"regime_key": "HIGH_VOL"},
        {"current_regime_key": "HIGH_VOL"},
        {"trend_direction": "SIDEWAYS"},
    )
    setup = hourly._trade_setup(
        agreement,
        100.0,
        {"horizon": "6h", "forecast_volatility": 0.02},
        None,
    )
    assert setup["action"] == "NO_TRADE"
    assert setup["take_profit"] is None
    assert setup["stop_loss"] is None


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


def test_trade_setup_prefers_candle_order_blocks_over_book_walls(hourly):
    agreement = evaluate_agreement(
        {"regime_key": "BEAR"},
        {"current_regime_key": "BEAR"},
        {"trend_direction": "BEAR"},
    )
    liquidity = {
        "flow": {"net_taker_notional": -6_300_000.0},
        "order_blocks": {
            "supply": [
                {
                    "side": "ask",
                    "low": 100.20,
                    "high": 100.30,
                    "center": 100.25,
                    "notional_usdt": 5_000_000.0,
                }
            ],
            "demand": [],
        },
        "candle_order_blocks": {
            "available": True,
            "supply": [
                {
                    "side": "ask",
                    "source": "candle_ob",
                    "low": 103.0,
                    "high": 104.0,
                    "center": 103.5,
                    "notional_usdt": None,
                    "mitigated": False,
                }
            ],
            "demand": [],
        },
    }
    setup = hourly._trade_setup(
        agreement,
        100.0,
        {"horizon": "6h", "forecast_volatility": 0.02},
        liquidity,
    )
    assert setup["action"] == "ENTER_SHORT"
    assert setup["stop_loss"]["source"] == "candle_order_block"
    assert setup["stop_loss"]["zone"]["source"] == "candle_ob"
    assert setup["stop_loss"]["price"] == pytest.approx(104.104)
    assert setup["candidate_stop_losses"][0]["source"] == "candle_order_block"


def test_trade_setup_falls_back_to_book_walls_when_candle_blocks_unavailable(hourly):
    agreement = evaluate_agreement(
        {"regime_key": "BULL"},
        {"current_regime_key": "BULL"},
        {"trend_direction": "BULL"},
    )
    liquidity = {
        "flow": {"net_taker_notional": 5_000_000.0},
        "order_blocks": {
            "demand": [
                {
                    "side": "bid",
                    "low": 98.0,
                    "high": 99.0,
                    "center": 98.5,
                    "notional_usdt": 2_000_000.0,
                }
            ],
            "supply": [],
        },
        "candle_order_blocks": {"available": False, "supply": [], "demand": []},
    }
    setup = hourly._trade_setup(
        agreement,
        100.0,
        {"horizon": "6h", "forecast_volatility": 0.02},
        liquidity,
    )
    assert setup["action"] == "ENTER_LONG"
    assert setup["stop_loss"]["source"] == "liquidity_wall"
    assert setup["stop_loss"]["price"] == pytest.approx(97.902)


def test_liquidity_lines_include_candle_order_blocks(hourly):
    liquidity = _sample_liquidity_snapshot()
    liquidity["candle_order_blocks"] = {
        "available": True,
        "supply": [{"low": 49_472.3, "high": 49_585.0, "side": "ask"}],
        "demand": [{"low": 48_665.0, "high": 49_071.3, "side": "bid"}],
    }
    lines = hourly._liquidity_lines(liquidity)
    assert any(
        line == "Candle OB: supply 49,472.3-49,585 | demand 48,665-49,071.3"
        for line in lines
    )
