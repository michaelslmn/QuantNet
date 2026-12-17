#!/usr/bin/env python3
"""Collect real Binance USD-M liquidity/order-flow data.

Examples:
  python scripts/collect_liquidity_data.py --mode once
  python scripts/collect_liquidity_data.py --mode ws --duration-seconds 300

This stores raw/derived parquet under data/liquidity/ (separate from OHLCV).
It never fabricates historical order book data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.liquidity_intelligence.collector import BinanceFuturesMarketClient, LiquidityCollector, collect_snapshot_once
from src.liquidity_intelligence.config import settings_from_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["once", "ws"], default="once")
    ap.add_argument("--duration-seconds", type=int, default=0, help="For ws mode; 0 means run until interrupted")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    settings = settings_from_config(cfg)
    settings.ensure_dirs()

    if args.mode == "once":
        res = collect_snapshot_once(settings, BinanceFuturesMarketClient(settings))
        print("Liquidity snapshot collected")
        for k, v in res.items():
            print(f"{k}: {v}")
        return

    collector = LiquidityCollector(settings)
    print(f"Starting websocket liquidity collector for {settings.symbol} ({settings.exchange})")
    print("Press Ctrl+C to stop.")
    try:
        stats = collector.run_ws(duration_s=(args.duration_seconds or None))
    except KeyboardInterrupt:
        collector.stop()
        stats = collector.stats
    print("Collector stopped")
    print(f"snapshots={stats.snapshots} depth_updates={stats.depth_updates} trades={stats.trades} liquidations={stats.liquidations} derived_rows={stats.derived_rows} reconnects={stats.reconnects} seq_gaps={stats.sequence_gaps}")
    if stats.errors:
        print("last errors:")
        for e in stats.errors[-10:]:
            print(" -", e)


if __name__ == "__main__":
    main()
