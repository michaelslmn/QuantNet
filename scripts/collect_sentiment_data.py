#!/usr/bin/env python3
"""Collect permitted public sentiment data and optionally run walk-forward."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.sentiment_intelligence.api import latest_sentiment_snapshot
from src.sentiment_intelligence.collectors import collect_all
from src.sentiment_intelligence.config import settings_from_config
from src.sentiment_intelligence.storage import load_parquet_dataset
from src.sentiment_intelligence.walk_forward import run_walk_forward


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--walk-forward", action="store_true")
    ap.add_argument("--no-walk-forward", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    settings = settings_from_config(cfg)
    settings.ensure_dirs()
    results = collect_all(settings)
    for k, v in results.items():
        print(k, v)
    if args.walk_forward or not args.no_walk_forward:
        # Canonical OHLCV dataset from config; no synthetic history is ever created.
        data_path = Path(str(cfg.get("data.path", "data/sincestart.parquet")))
        if data_path.exists():
            bars = load_parquet_dataset(data_path)
            result = run_walk_forward(bars, settings=settings)
            print(f"walk-forward: forecasts={len(result.forecasts)} outcomes={len(result.outcomes)} failures={len(result.failures)}")
            if result.failures:
                for f in result.failures[:10]:
                    print(" -", f)
        else:
            print(f"walk-forward skipped: canonical dataset not found at {data_path}")
    print(latest_sentiment_snapshot(settings))


if __name__ == "__main__":
    main()
