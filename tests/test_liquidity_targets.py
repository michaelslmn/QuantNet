import numpy as np
import pandas as pd
from src.liquidity_intelligence.targets import build_targets


def test_liquidity_targets_forward_and_no_leakage():
    # craft series where future window differs from past
    n = 30
    df = pd.DataFrame({
        "feature_time": pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC"),
        "spread_bps": [1.0]*20 + [5.0]*10,
        "total_depth_qty": [1000.0]*20 + [100.0]*10,
        "order_flow_imbalance": [0.1]*20 + [-0.5]*10,
        "aggressive_buy_notional": [100.0]*n,
        "aggressive_sell_notional": [100.0]*n,
        "buy_pressure_score": [0.5]*20 + [0.2]*10,
        "sell_pressure_score": [0.5]*20 + [0.8]*10,
        "buy_100000usdt_impact_bps": [1.0]*20 + [10.0]*10,
        "sell_100000usdt_impact_bps": [1.0]*20 + [10.0]*10,
        "buy_100000usdt_slippage_bps": [1.0]*20 + [10.0]*10,
        "sell_100000usdt_slippage_bps": [1.0]*20 + [10.0]*10,
        "liq_event_count": [0]*20 + [10]*10,
        "liq_notional": [0.0]*20 + [200000.0]*10,
        "large_trade_count": [0]*20 + [5]*10,
        "mid_price": [100.0]*n,
        "liquidity_score": [80.0]*20 + [20.0]*10,
    })
    targets = build_targets(df, horizons=[2], settings={"targets": {"spread_expansion_bps_threshold":1.0, "liquidity_deterioration_pct":0.2, "cascade_liq_count_threshold":5, "cascade_notional_usdt_threshold":1000000.0, "large_trade_intensity_quantile":0.95}})
    # at index 18 (before jump), future window includes jump values
    row = targets.iloc[18]
    assert bool(row["target_mature_h2"]) is True
    assert row["y_spread_bps_h2"] > 1.0
    assert row["y_depletion_h2"] == 1.0
    # at index 0, far from jump, should not see future jump
    row0 = targets.iloc[0]
    assert row0["y_spread_bps_h2"] == 1.0
    assert row0["y_depletion_h2"] == 0.0
