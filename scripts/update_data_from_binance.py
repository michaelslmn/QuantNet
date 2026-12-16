#!/usr/bin/env python3
"""Update the bundled BTCUSDT 15m futures file from the Binance REST API.

This is used by GitHub Actions (and can also be run by hand). GitHub-hosted runners
are outside the region that blocks Binance for Streamlit Cloud, so no proxy is needed
by default. Optional proxy secrets are still honoured if a runner is ever relocated.

Only the tail is re-fetched: ``QUANTNET_LOOKBACK_DAYS`` (default 2) controls the
overlap. Any bar that was saved while still forming is therefore corrected on the
next run, and the still-forming bar itself is never written.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.market_data import BinanceKlinesClient, update_local_file  # noqa: E402


def main() -> None:
    symbol = os.getenv("BINANCE_SYMBOL", "BTCUSDT").strip().upper()
    interval = os.getenv("BINANCE_INTERVAL", "15m").strip()
    target = ROOT / os.getenv("QUANTNET_DATA_FILE", "data/sincestart.parquet")
    lookback_days = int(os.getenv("QUANTNET_LOOKBACK_DAYS", "2"))

    base_url = os.getenv("BINANCE_FUTURES_BASE_URL", "").strip() or None
    url_template = os.getenv("BINANCE_PROXY_URL_TEMPLATE", "").strip() or None
    if url_template and "{url" not in url_template:
        raise SystemExit(
            "BINANCE_PROXY_URL_TEMPLATE must contain {url} or {urlencoded}"
        )

    client = BinanceKlinesClient(
        symbol=symbol,
        interval=interval,
        market="futures",
        base_url=base_url,
        url_template=url_template,
        min_interval_s=0.25,
    )
    result = update_local_file(
        client,
        target,
        lookback_days=lookback_days,
        limit=1000,
        drop_incomplete=True,
    )
    print(result.summary())
    if result.last is not None:
        print(f"Last stored complete bar: {result.last:%Y-%m-%d %H:%M:%S} UTC")
    if not result.rows_written:
        print("No new complete candles; nothing to commit.")


if __name__ == "__main__":
    main()
