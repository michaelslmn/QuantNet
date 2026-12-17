import pandas as pd
from src.liquidity_intelligence.features import trade_flow_features
from src.liquidity_intelligence.score import compute_liquidity_score


def test_trade_flow_aggressor_side_and_large_trade():
    trades = [
        {"qty": 1.0, "price": 100.0, "quote_qty": 100.0, "is_buyer_maker": False, "event_time": "2026-01-01T00:00:00Z"}, # buy aggressor
        {"qty": 2.0, "price": 100.0, "quote_qty": 200.0, "is_buyer_maker": True,  "event_time": "2026-01-01T00:00:01Z"}, # sell aggressor
        {"qty": 10.0,"price": 100.0, "quote_qty":1000.0,"is_buyer_maker": False, "event_time": "2026-01-01T00:00:02Z"}, # large buy
    ]
    out = trade_flow_features(trades, large_trade_quantile=0.5, large_trade_lookback=100)
    assert out["trade_count"] == 3
    assert out["aggressive_buy_qty"] == 11.0
    assert out["aggressive_sell_qty"] == 2.0
    assert out["net_taker_qty"] == 9.0
    assert out["large_trade_count"] >= 1
    assert out["large_buy_count"] >= 1


def test_liquidity_score_is_bounded_and_directional():
    df = pd.DataFrame({
        "feature_time": pd.date_range("2026-01-01", periods=40, freq="min", tz="UTC"),
        "spread_bps": [5.0]*20 + [1.0]*20,
        "total_depth_qty": [100.0]*20 + [500.0]*20,
        "order_flow_imbalance": [0.0]*40,
        "imbalance_top20": [0.0]*40,
        "replenishment_300s": [1.0]*40,
        "deterioration_300s": [1.0]*20 + [0.1]*20,
        "buy_100000usdt_slippage_bps": [10.0]*20 + [1.0]*20,
        "sell_100000usdt_slippage_bps": [10.0]*20 + [1.0]*20,
    })
    scored = compute_liquidity_score(df, {"score": {"weights": {"spread_bps":0.25,"total_depth":0.2,"imbalance_abs":0.1,"replenishment":0.15,"deterioration":0.15,"execution_cost_bps":0.15}, "regime_thresholds": {"high":75,"normal":50,"low":25}}})
    assert scored["liquidity_score"].between(0,100).all()
    assert scored["liquidity_score"].iloc[-1] > scored["liquidity_score"].iloc[0]
    assert scored["liquidity_regime"].iloc[-1] in {"HIGH LIQUIDITY","NORMAL LIQUIDITY","LOW LIQUIDITY","CRITICAL LIQUIDITY"}
