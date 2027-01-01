"""Offline tests for the live REST liquidity snapshot used by alerts."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src.liquidity_intelligence.snapshot import (
    collect_live_snapshot,
    fetch_recent_agg_trades,
    snapshot_options,
)


NOW = pd.Timestamp("2027-01-01 06:00:00", tz="UTC")
NOW_MS = int(NOW.timestamp() * 1000)


def _trade(agg_id: int, ts_ms: int, price: float, qty: float, buyer_maker: bool):
    return {
        "a": agg_id,
        "p": str(price),
        "q": str(qty),
        "T": int(ts_ms),
        "m": bool(buyer_maker),
        "f": agg_id * 10,
        "l": agg_id * 10 + 1,
    }


class FakeClient:
    def __init__(self, *, fail_depth: bool = False):
        self.fail_depth = fail_depth
        self.calls = []
        self.depth = {
            "lastUpdateId": 42,
            "bids": [
                ["99.90", "100"],
                ["99.80", "20"],
                ["99.00", "200"],
                ["98.00", "10"],
            ],
            "asks": [
                ["100.10", "100"],
                ["101.00", "300"],
                ["101.01", "200"],
                ["102.00", "10"],
            ],
        }
        self.pages = {
            None: [
                _trade(1, NOW_MS - 60_000, 100.0, 5.0, False),   # buy $500
                _trade(2, NOW_MS - 30_000, 100.0, 20.0, False),  # large buy $2000
                _trade(3, NOW_MS - 10_000, 100.0, 8.0, True),    # sell $800
            ],
            # Second page is requested with endTime=oldest(page1)-1.
            NOW_MS - 60_001: [
                _trade(4, NOW_MS - 500_000, 100.0, 15.0, True),  # large sell $1500
                _trade(5, NOW_MS - 950_000, 100.0, 50.0, True),  # outside 15m window
            ],
        }

    def depth_snapshot(self, symbol=None, limit=None):
        self.calls.append(("depth", limit))
        if self.fail_depth:
            raise RuntimeError("depth unavailable")
        return self.depth

    def agg_trades(
        self, symbol=None, limit=500, start_time_ms=None, end_time_ms=None
    ):
        self.calls.append(("agg_trades", limit, end_time_ms))
        if end_time_ms is None:
            return list(self.pages[None])
        return list(self.pages.get(end_time_ms, []))

    def mark_price(self, symbol=None):
        return {
            "markPrice": "100.05",
            "indexPrice": "100.00",
            "lastFundingRate": "0.0001",
        }

    def open_interest(self, symbol=None):
        return {"openInterest": "12345.67", "time": NOW_MS - 2000}


def _settings():
    return SimpleNamespace(
        symbol="BTCUSDT",
        exchange="binance_usd_m_futures",
        collector={
            "snapshot_limit": 1000,
            "max_book_levels": 200,
        },
        raw={
            "snapshot": {
                "flow_window_minutes": 15,
                "trade_page_limit": 2,
                "max_trade_pages": 4,
                "large_trade_min_usdt": 1000,
                "largest_prints": 5,
                "wall_top_n": 5,
                "wall_cluster_pct": 0.0,
                "wall_max_distance_pct": 2.0,
                "wall_separation_pct": 0.05,
                "min_wall_notional_usdt": 5000,
                "depth_bps": 25,
            }
        },
    )


def test_fetch_recent_agg_trades_pages_backwards_and_respects_window():
    client = FakeClient()
    trades = fetch_recent_agg_trades(
        client,
        now_ms=NOW_MS,
        window_minutes=15,
        page_limit=2,
        max_pages=4,
    )
    ids = [trade["agg_trade_id"] for trade in trades]
    assert ids == [4, 1, 2, 3]
    # Page 2 must request just before the oldest trade of page 1.
    assert ("agg_trades", 2, NOW_MS - 60_001) in client.calls


def test_collect_live_snapshot_builds_book_flow_walls_and_zones():
    snapshot = collect_live_snapshot(
        _settings(), client=FakeClient(), now=NOW
    )
    assert snapshot["available"] is True
    assert snapshot["errors"] == []
    assert snapshot["captured_at"] == NOW.isoformat()
    assert snapshot["mid_price"] == pytest.approx(100.0)
    assert snapshot["spread_bps"] == pytest.approx(20.0)

    book = snapshot["book"]
    assert book["depth_bps"] == 25
    assert book["bid_notional"] > 0
    assert book["ask_notional"] > 0
    assert book["imbalance"] is not None

    ask_walls = snapshot["walls"]["ask"]
    bid_walls = snapshot["walls"]["bid"]
    assert ask_walls and bid_walls
    top_ask = ask_walls[0]
    assert top_ask["low"] == pytest.approx(101.0)
    assert top_ask["high"] == pytest.approx(101.0)
    assert top_ask["notional_usdt"] == pytest.approx(300 * 101.0)
    assert top_ask["levels"] == 1
    assert top_ask["side"] == "ask"

    supply = snapshot["order_blocks"]["supply"]
    demand = snapshot["order_blocks"]["demand"]
    assert supply and demand
    assert all(zone["side"] == "ask" for zone in supply)
    assert all(zone["side"] == "bid" for zone in demand)
    assert supply[0]["distance_pct"] <= supply[-1]["distance_pct"]
    assert demand[0]["distance_pct"] <= demand[-1]["distance_pct"]

    flow = snapshot["flow"]
    assert flow["trade_count"] == 4
    assert flow["buy_notional"] == pytest.approx(2500.0)
    assert flow["sell_notional"] == pytest.approx(2300.0)
    assert flow["net_taker_notional"] == pytest.approx(200.0)
    assert flow["large_trade_count"] == 2
    assert flow["large_buy_count"] == 1
    assert flow["large_sell_count"] == 1
    assert flow["large_buy_notional"] == pytest.approx(2000.0)
    assert flow["large_sell_notional"] == pytest.approx(1500.0)
    assert flow["largest_prints"][0]["notional_usdt"] == pytest.approx(2000.0)
    assert flow["largest_prints"][0]["side"] == "buy"
    assert flow["largest_prints"][1]["side"] == "sell"

    derivatives = snapshot["derivatives"]
    assert derivatives["open_interest"] == pytest.approx(12345.67)
    assert derivatives["funding_rate"] == pytest.approx(0.0001)
    assert derivatives["mark_price"] == pytest.approx(100.05)
    assert snapshot["liquidations"] is None


def test_collect_live_snapshot_keeps_partial_data_when_depth_fails():
    snapshot = collect_live_snapshot(
        _settings(), client=FakeClient(fail_depth=True), now=NOW
    )
    assert snapshot["available"] is True
    assert snapshot["book"] is None
    assert snapshot["mid_price"] is None
    assert snapshot["walls"] == {"ask": [], "bid": []}
    assert snapshot["order_blocks"] == {"supply": [], "demand": []}
    assert snapshot["flow"]["trade_count"] == 4
    assert any(error.startswith("depth:") for error in snapshot["errors"])


def test_snapshot_options_accepts_full_config_or_section():
    full = {
        "liquidity_intelligence": {
            "snapshot": {"flow_window_minutes": 5, "large_trade_min_usdt": 250000}
        }
    }
    opts = snapshot_options(full)
    assert opts["flow_window_minutes"] == 5
    assert opts["large_trade_min_usdt"] == 250000
    section = {"snapshot": {"wall_top_n": 3}}
    opts2 = snapshot_options(section)
    assert opts2["wall_top_n"] == 3
    assert opts2["flow_window_minutes"] == 15
