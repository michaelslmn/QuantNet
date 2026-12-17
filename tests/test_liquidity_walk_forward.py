import pandas as pd
import numpy as np
from src.liquidity_intelligence.walk_forward import run_walk_forward
from src.liquidity_intelligence.config import settings_from_mapping


def _make_settings(tmp_path):
    raw = {
        "liquidity_intelligence": {
            "enabled": True,
            "symbol": "BTCUSDT",
            "exchange": "binance_usd_m_futures",
            "bar_minutes": 15,
            "primary_horizon": "1h",
            "horizons": {"15m": 1, "1h": 2},
            "collector": {"feature_interval_s": 60, "depth_bps_levels":[1,5,10,25], "max_book_levels": 200},
            "features": {"rolling_windows_s":[60,300], "impact_order_sizes_usdt":[10000,100000], "large_trade_quantile":0.9, "large_trade_lookback":50},
            "targets": {"spread_expansion_bps_threshold":0.1, "liquidity_deterioration_pct":0.1, "cascade_liq_count_threshold":2, "cascade_notional_usdt_threshold":1000.0, "large_trade_intensity_quantile":0.9},
            "score": {"weights": {"spread_bps":0.25,"total_depth":0.2,"imbalance_abs":0.1,"replenishment":0.15,"deterioration":0.15,"execution_cost_bps":0.15}, "regime_thresholds":{"high":75,"normal":50,"low":25}},
            "models": {"baseline":{"enabled":True},"rolling":{"enabled":True},"ridge":{"enabled":True},"random_forest":{"enabled":False},"lightgbm":{"enabled":False}},
            "walk_forward": {"initial_train_rows": 30, "min_train_rows": 20, "forecast_every_rows": 5, "refit_every_rows": 10, "max_origins": 20, "max_train_rows": None, "embargo_rows": None},
            "evaluation": {"min_samples": 5},
            "storage": {"root": str(tmp_path/"data"/"liquidity"), "derived_dir":"derived"},
            "artifacts_dir": str(tmp_path/"outputs"/"liquidity_intelligence"),
            "ledger_file": "forecasts.parquet",
            "outcomes_file": "outcomes.parquet",
            "experiments_subdir": "experiments",
        }
    }
    return settings_from_mapping(raw)


def test_walk_forward_runs_on_real_derived_rows(tmp_path):
    settings = _make_settings(tmp_path)
    settings.ensure_dirs()
    n=80
    ts = pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC")
    df = pd.DataFrame({
        "feature_time": ts,
        "symbol": "BTCUSDT",
        "exchange": "binance_usd_m_futures",
        "book_synced": True,
        "mid_price": 100.0 + np.sin(np.linspace(0,6,n)),
        "spread_bps": 1.0 + np.linspace(0,1,n),
        "bid_depth_qty": 1000 - np.linspace(0,200,n),
        "ask_depth_qty": 1000 - np.linspace(0,150,n),
        "total_depth_qty": 2000 - np.linspace(0,350,n),
        "depth_imbalance": np.linspace(-0.1,0.1,n),
        "order_flow_imbalance": np.linspace(-0.2,0.2,n),
        "buy_pressure_score": 0.5 + np.linspace(-0.1,0.1,n),
        "sell_pressure_score": 0.5 + np.linspace(0.1,-0.1,n),
        "aggressive_buy_notional": 1000 + np.linspace(0,500,n),
        "aggressive_sell_notional": 1000 + np.linspace(500,0,n),
        "net_taker_notional": np.linspace(-500,500,n),
        "large_trade_count": (np.linspace(0,10,n)).astype(int),
        "buy_100000usdt_slippage_bps": 1.0 + np.linspace(0,2,n),
        "sell_100000usdt_slippage_bps": 1.0 + np.linspace(0,2,n),
        "buy_100000usdt_impact_bps": 0.5 + np.linspace(0,1,n),
        "sell_100000usdt_impact_bps": 0.5 + np.linspace(0,1,n),
        "liq_event_count": (np.linspace(0,5,n)).astype(int),
        "liq_notional": np.linspace(0,200000,n),
        "liq_buy_notional": np.linspace(0,100000,n),
        "liq_sell_notional": np.linspace(0,100000,n),
    })
    out = settings.derived_dir() / "date=2026-01-01" / "micro_features_test.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    result = run_walk_forward(settings=settings)
    assert len(result.forecasts) > 0
    assert len(result.outcomes) > 0
    assert {"liquidity_score","bid_ask_spread_bps","liquidity_depletion","liquidation_cascade"}.issubset(set(result.forecasts["task"].astype(str)))
    assert (result.forecasts["horizon_label"].astype(str).isin(["15m","1h"]).all())
