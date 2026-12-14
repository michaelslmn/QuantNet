#!/usr/bin/env python
"""run_expected_range.py - calibrated expected high-low price ranges.

Runs the same causal engine as the **EXPECTED PRICE RANGE** section on Price &
regimes, without Streamlit:

* fits a horizon-scaled HAR/ATR ridge candidate and LightGBM Q10/Q50/Q90 heads;
* selects the candidate using previous out-of-sample interval scores;
* applies joint split-conformal calibration using only matured past outcomes;
* writes the append-only prediction/outcome ledgers and one experiment folder.

Nothing is overwritten.  A second invocation appends rows with a new
``experiment_id``.  Immature forecasts never receive an outcome row.

Examples
--------
    python experiments/run_expected_range.py --bars 40000 --origins 300
    python experiments/run_expected_range.py --data data/sincestart.parquet --bars 40000 --latest
    python experiments/run_expected_range.py --models volatility --summary-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_loader import load_ohlcv  # noqa: E402
from src.expected_range.config import MODEL_ORDER, settings_from_config  # noqa: E402
from src.expected_range.walk_forward import forecast_latest, run_walk_forward  # noqa: E402


DEFAULT_DATA = ROOT / "data" / "sincestart.parquet"


def _fmt(value: Any, digits: int = 5) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "N/A" if not np.isfinite(number) else f"{number:.{digits}f}"


def _fmt_pct(value: Any) -> str:
    number = _fmt(value, 4)
    return "N/A" if number == "N/A" else f"{float(number) * 100:.2f}%"


def _build_settings(args: argparse.Namespace):
    cfg = load_config()
    settings = settings_from_config(cfg)
    if args.models:
        unknown = [m for m in args.models if m not in MODEL_ORDER]
        if unknown:
            raise SystemExit(f"unknown models: {unknown}; allowed: {list(MODEL_ORDER)}")
        for model in MODEL_ORDER:
            settings.models[model]["enabled"] = model in args.models
        settings.enabled_models = tuple(m for m in MODEL_ORDER if m in args.models)
        if not settings.enabled_models:
            raise SystemExit("--models must select at least one candidate")
    overrides = {
        "forecast_every_bars": args.forecast_every,
        "refit_every_bars": args.refit_every,
        "max_origins": args.origins,
    }
    for key, value in overrides.items():
        if value is not None:
            settings.walk_forward[key] = int(value)
    if settings.walk_forward["forecast_every_bars"] < 1:
        raise SystemExit("--forecast-every must be >= 1")
    return cfg, settings


def _print_summary(result: Any, settings: Any) -> None:
    summary = result.validation["summary"]
    if result.manifest.get("validation_source") == "full_ledger_same_config":
        print(
            f"new forecasts pending ({result.manifest.get('n_batch_outcomes', 0)} matured); "
            "reporting matured history from the same config, not the pending batch"
        )
    print("\n== Expected high-low range ==")
    print(
        f"origins={result.n_origins:,} forecasts={result.n_predictions:,} "
        f"matured={result.n_outcomes:,}"
    )
    print(f"confidence target={_fmt_pct(settings.target_coverage)}")
    print(
        f"PICP joint={_fmt_pct(summary['picp_joint'])} "
        f"upper={_fmt_pct(summary['picp_upper'])} lower={_fmt_pct(summary['picp_lower'])}"
    )
    print(
        f"MPIW={_fmt_pct(summary['mpiw_pct'])} "
        f"coverage deviation={_fmt_pct(summary['coverage_deviation'])} "
        f"interval score={_fmt(summary['mean_interval_score'], 6)}"
    )
    status = "VALIDATED" if summary["status"] == "validated" else "NOT YET VALIDATED"
    print(f"validation status: {status} (n={summary['n']:,})")
    comparison = result.validation["by_method"]
    if comparison is not None and not comparison.empty:
        print("\n== Selected method / out-of-sample comparison ==")
        print(comparison.to_string(index=False))
    by_horizon = result.validation["by_horizon"]
    if by_horizon is not None and not by_horizon.empty:
        print("\n== Coverage by horizon ==")
        print(by_horizon.to_string(index=False))
    if result.failures:
        print(f"\nfailures ({len(result.failures)}): {result.failures[:5]}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="OHLCV CSV/parquet")
    parser.add_argument("--bars", type=int, default=None, help="use the last N candles")
    parser.add_argument("--origins", type=int, default=None, help="cap on forecast origins")
    parser.add_argument("--forecast-every", type=int, default=None, help="forecast cadence in bars")
    parser.add_argument("--refit-every", type=int, default=None, help="model refit cadence in bars")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_ORDER), default=None)
    parser.add_argument("--latest", action="store_true", help="forecast only at the newest closed bar")
    parser.add_argument("--summary-only", action="store_true", help="do not write ledgers or artifacts")
    args = parser.parse_args(argv)

    cfg, settings = _build_settings(args)
    started = time.perf_counter()
    frame, report = load_ohlcv(args.data, cfg)
    if report is not None and getattr(report, "warnings", None):
        print(f"loader warnings: {report.warnings}")
    if args.bars and len(frame) > args.bars:
        frame = frame.tail(int(args.bars)).copy()
    print(
        f"data: {Path(args.data).name} {len(frame)} bars "
        f"{frame.index[0]} .. {frame.index[-1]}"
    )
    print(f"models: {list(settings.enabled_models)}")
    print(f"config hash: {settings.config_hash()}")

    def progress(message: str) -> None:
        print(message, flush=True)

    if args.latest:
        result = forecast_latest(
            frame,
            cfg=cfg,
            settings=settings,
            write_ledger=not args.summary_only,
            write_artifacts=not args.summary_only,
            progress=progress,
        )
    else:
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            write_ledger=not args.summary_only,
            write_artifacts=not args.summary_only,
            progress=progress,
        )
    _print_summary(result, settings)
    print(f"\nexperiment: {result.experiment_id}")
    print(f"wall seconds: {time.perf_counter() - started:.1f}")
    if not args.summary_only:
        print(f"ledger: {settings.ledger_path()}")
        print(f"outcomes: {settings.outcomes_path()}")
        print(f"artifacts: {settings.experiments_dir() / result.experiment_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
