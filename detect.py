#!/usr/bin/env python
"""
detect.py - read the current BTC/USDT market regime from a trained model.

The posterior reported here is the **filtered** (forward-only) posterior, so the
reading at candle ``T`` depends on nothing after ``T``. A smoothed posterior is also
available behind ``--research`` and is always labelled as research-only.

Examples
--------
    python detect.py --data data/btcusdt_15m.csv --model models/hmm_model.pkl
    python detect.py --data data/btcusdt_15m.csv --json
    python detect.py --data data/btcusdt_15m.csv --quantnet > regime.json
    python detect.py --data data/btcusdt_15m.csv --research --history 500
    # incremental: keep the exact forward state between calls
    python detect.py --data data/btcusdt_15m.csv --state-in state.json --state-out state.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import resolve_path
from src.data_loader import load_ohlcv
from src.online_detector import RegimeDetector, describe_current_regime
from src.validation import validate_ohlcv

QUANTNET_FIELDS = (
    "timestamp", "regime", "regime_state", "regime_probability",
    "p_bull", "p_bear", "p_sideways", "p_high_vol", "p_low_vol",
    "volatility", "trend_strength", "confidence", "posterior_type",
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="detect.py",
        description="Detect the current BTC/USDT market regime (live-safe, filtered posterior).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default=None, help="CSV/Parquet OHLCV path (default: config data.path)")
    p.add_argument("--model", default="models/hmm_model.pkl", help="trained model bundle")
    p.add_argument("--config", default=None, help="YAML config file (default: from the model bundle)")
    p.add_argument("--json", action="store_true", help="print the full payload as JSON and exit")
    p.add_argument("--quantnet", action="store_true",
                   help="print only the QuantNet risk-engine fields as JSON")
    p.add_argument("--research", action="store_true",
                   help="also show the smoothed (research-only) posterior for comparison")
    p.add_argument("--history", type=int, default=0,
                   help="also print a table of the last N filtered regime readings")
    p.add_argument("--history-bars", type=int, default=None,
                   help="candle buffer retained for the feature stage (default from config)")
    p.add_argument("--state-in", default=None,
                   help="JSON file with a carried forward-filter state (exact streaming)")
    p.add_argument("--state-out", default=None,
                   help="write the updated forward-filter state to this JSON file")
    p.add_argument("--skip-validation", action="store_true", help="skip the data-quality checks")
    p.add_argument("--quiet", action="store_true", help="suppress the pretty report")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    detector = RegimeDetector.load(args.model, args.config, history_bars=args.history_bars)
    cfg = detector.cfg

    data_path = args.data or str(cfg.get("data.path"))
    ohlcv, load_report = load_ohlcv(data_path, cfg)

    if not args.skip_validation:
        report = validate_ohlcv(ohlcv, str(cfg.get("data.timeframe", "15m")))
        if not args.quiet:
            if report.ok:
                print(f"[detect] data quality: {report.worst_severity} "
                      f"({len(report.warnings)} warning(s), {len(report.errors)} error(s))")
                for w in report.warnings:
                    print(f"[detect][warn] {w.message}")
            else:
                print("[detect][FAIL] data quality errors:")
                for e in report.errors:
                    print(f"    {e.message}")
                return 2

    carried: Optional[np.ndarray] = None
    if args.state_in and Path(args.state_in).exists():
        with open(args.state_in, "r", encoding="utf-8") as fh:
            carried = np.asarray(json.load(fh)["filtered_posterior"], dtype="float64")

    payload = detector.detect_current_regime(ohlcv, filter_state=carried)

    if args.research:
        research = detector.detect(ohlcv, include_smoothed=True)
        last = research.iloc[-1]
        payload["research_only"] = {
            "smoothed_regime": str(last["smoothed_regime_RESEARCH_ONLY"]),
            "smoothed_probability": float(last["smoothed_probability_RESEARCH_ONLY"]),
            "filtered_regime": str(last["regime_label"]),
            "filtered_probability": float(last["state_probability"]),
            "n_bars_where_filtered_equals_smoothed":
                float((research["filtered_state"].to_numpy()
                       == research["smoothed_state_RESEARCH_ONLY"].to_numpy()).mean()),
            "warning": "SMOOTHED uses future observations - research only, never a live signal",
        }

    if args.state_out:
        target = resolve_path(args.state_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        state = payload.get("state_probabilities", {})
        vec = np.array([state[k] for k in sorted(state, key=lambda x: int(x))], dtype="float64")
        with open(target, "w", encoding="utf-8") as fh:
            json.dump({
                "timestamp": payload.get("timestamp"),
                "filtered_posterior": vec.tolist(),
                "note": "Pass back with --state-in for exact incremental filtering.",
            }, fh, indent=2)

    if args.quantnet:
        print(json.dumps({k: payload.get(k) for k in QUANTNET_FIELDS}, indent=2, default=str))
        return 0

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if args.history > 0:
        series = detector.detect(ohlcv)
        tail = series.tail(args.history)
        show = ["regime_label", "state_probability", "confidence", "confidence_gap", "posterior_type"]
        show = [c for c in show if c in tail.columns]
        if not args.quiet:
            print()
            print(f"[detect] last {len(tail)} filtered readings (LIVE-SAFE):")
            print(tail[show].to_string())

    if not args.quiet:
        print()
        describe_current_regime(payload)
        print(f"model : {args.model}")
        print(f"data  : {data_path}  ({load_report.n_rows_loaded:,} candles, "
              f"{load_report.inferred_freq or cfg.get('data.timeframe')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
