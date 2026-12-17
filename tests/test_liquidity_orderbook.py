import pandas as pd
from src.liquidity_intelligence.orderbook import LocalOrderBook


def test_orderbook_sync_applies_first_event_and_updates():
    book = LocalOrderBook("BTCUSDT")
    snap = {"lastUpdateId": 10, "bids": [["100.0","2.0"],["99.0","1.0"]], "asks": [["101.0","1.5"],["102.0","3.0"]]}
    book.load_snapshot(snap, event_time="2026-01-01T00:00:00Z")
    assert book.state.synced is True
    # first event must bridge lastUpdateId+1
    evt = {"U": 9, "u": 11, "pu": 10, "b": [["100.0","1.0"]], "a": [["101.0","0.0"],["100.5","2.0"]]}
    res = book.apply_depth_event(evt, event_time="2026-01-01T00:00:01Z")
    assert res["applied"] is True
    assert book.best_bid()[0] == 100.0
    assert book.best_bid()[1] == 1.0
    assert book.best_ask()[0] == 100.5
    assert book.state.last_event_u == 11


def test_orderbook_sequence_gap_requires_resync():
    book = LocalOrderBook("BTCUSDT")
    book.load_snapshot({"lastUpdateId": 10, "bids": [["100","1"]], "asks": [["101","1"]]}, event_time="t0")
    book.apply_depth_event({"U":10,"u":11,"pu":10,"b":[],"a":[]}, event_time="t1")
    try:
        book.apply_depth_event({"U":13,"u":14,"pu":13,"b":[],"a":[]}, event_time="t2")
        assert False, "expected gap"
    except Exception:
        pass
    assert book.state.synced is False
    assert book.state.sequence_gap_count >= 1
