"""Offline tests for Pine-style candle order blocks."""

from __future__ import annotations

import pandas as pd
import pytest

from src.liquidity_intelligence.order_blocks import (
    candle_order_blocks,
    order_block_options,
)


def _frame(rows):
    index = pd.date_range("2027-01-01 00:00:00", periods=len(rows), freq="15min", tz="UTC")
    return pd.DataFrame(
        rows,
        columns=["open", "high", "low", "close"],
        index=index,
    )


def test_bearish_break_creates_supply_from_last_bullish_candle():
    # Prior 3-bar low is 94 (bars 0-2). Bar 3 is bullish leaving a supply
    # candidate, bar 4 breaks below the prior low, creating the supply block.
    rows = [
        (96, 97, 94, 95),   # 0
        (95, 96, 94, 95),   # 1
        (95, 96, 94, 95),   # 2  prior low = 94
        (95, 98, 94.5, 97), # 3  last bullish candle, high 98 low 94.5
        (97, 97.5, 92, 92.5),  # 4 close 92.5 < prior low 94 -> bearish BOS
        (92.5, 93, 91, 92),    # 5
    ]
    result = candle_order_blocks(
        _frame(rows),
        {"candle_range": 3, "max_distance_pct": 50.0, "max_origin_age_bars": 100},
    )
    assert result["available"] is True
    assert len(result["supply"]) == 1
    zone = result["supply"][0]
    assert zone["source"] == "candle_ob"
    assert zone["low"] == pytest.approx(94.5)
    # Top = highest high since the last up candle, including the break bar.
    assert zone["high"] == pytest.approx(98.0)
    assert zone["origin_index"] == 3
    assert zone["formed_index"] == 4
    assert zone["side"] == "ask"


def test_bullish_break_creates_demand_from_last_bearish_candle():
    rows = [
        (100, 103, 102, 102),  # 0
        (102, 103, 102, 102),  # 1
        (102, 103, 102, 102),  # 2 prior high = 103
        (102, 103, 99, 100),   # 3 last bearish candle, high 103 low 99
        (100, 106, 99.5, 105), # 4 close 105 > prior high 103 -> bullish BOS
        (105, 107, 104, 106),  # 5
    ]
    result = candle_order_blocks(
        _frame(rows),
        {"candle_range": 3, "max_distance_pct": 50.0, "max_origin_age_bars": 100},
    )
    assert result["available"] is True
    assert len(result["demand"]) == 1
    zone = result["demand"][0]
    assert zone["low"] == pytest.approx(99.0)
    assert zone["high"] == pytest.approx(103.0)
    assert zone["origin_index"] == 3
    assert zone["formed_index"] == 4
    assert zone["side"] == "bid"


def test_mitigated_and_invalidated_zones():
    # Bar 4 creates supply [94.5, 98]; bar 5 wick retests it (mitigated).
    # Bar 6 closes above 98, invalidating the supply block.
    rows = [
        (96, 97, 94, 95),
        (95, 96, 94, 95),
        (95, 96, 94, 95),
        (95, 98, 94.5, 97),
        (97, 97.5, 92, 92.5),
        (92.5, 97.0, 92.0, 96.0),  # trades into 94.5-98 -> mitigated
    ]
    result = candle_order_blocks(
        _frame(rows),
        {"candle_range": 3, "max_distance_pct": 50.0, "max_origin_age_bars": 100},
    )
    assert len(result["supply"]) == 1
    assert result["supply"][0]["mitigated"] is True

    rows.append((96.0, 99.0, 95.5, 98.5))  # close above 98 -> removed
    result = candle_order_blocks(
        _frame(rows),
        {"candle_range": 3, "max_distance_pct": 50.0, "max_origin_age_bars": 100},
    )
    assert result["supply"] == []


def test_demand_invalidated_by_close_below_low():
    rows = [
        (100, 103, 102, 102),
        (102, 103, 102, 102),
        (102, 103, 102, 102),
        (102, 103, 99, 100),
        (100, 106, 99.5, 105),  # demand [99, 103]
        (105, 105.5, 98.5, 98.8),  # close below 99 -> removed
    ]
    result = candle_order_blocks(
        _frame(rows),
        {"candle_range": 3, "max_distance_pct": 50.0, "max_origin_age_bars": 100},
    )
    assert result["demand"] == []


def test_options_resolution_and_insufficient_data():
    opts = order_block_options(
        {"liquidity_intelligence": {"order_blocks": {"candle_range": 40, "top_n": 3}}}
    )
    assert opts["candle_range"] == 40
    assert opts["top_n"] == 3
    result = candle_order_blocks(_frame([(1, 2, 0.5, 1.5)]), opts)
    assert result["available"] is False
    assert result["supply"] == []
    assert result["demand"] == []
