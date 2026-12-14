#!/usr/bin/env python
"""run_trend_reversal.py - real walk-forward reversal probabilities.

Runs the Trend Reversal engine end to end on a candle file:

* reuses Trend Intelligence's causal trend state;
* detects objective CHoCH/BOS reversal events with an ATR noise band and
  clusters nearby breaks so pullbacks are not labelled reversals;
* fits logistic regression, LightGBM, XGBoost and random forest per trend and
  horizon with chronological validation-based calibration;
* emits out-of-sample calibrated probabilities for 1h/3h/6h/12h/24h;
* appends immutable predictions and outcomes and writes an experiment folder.

Nothing existing is overwritten.  No metric or probability is fabricated: if
the ledger is empty the summary says so explicitly.

Examples
--------
    python experiments/run_trend_reversal.py --bars 30000 --origins 200
    python experiments/run_trend_reversal.py --models logistic_regression lightgbm
    python experiments/run_trend_reversal.py --summary-only
    python experiments/run_trend_reversal.py --calibration isotonic
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_loader import load_ohlcv  # noqa: E402
from src.trend_reversal.api import TrendReversalAPI  # noqa: E402
from src.trend_reversal.config import MODEL_ORDER, settings_from_config  # noqa: E402
from src.trend_reversal.walk_forward import run_walk_forward  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "sincestart.parquet"


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "N/A"
    return f"{number:.{digits}f}"


def _build_settings(args: argparse.Namespace):
    cfg = load_config()
    settings = settings_from_config(cfg)
    if args.models:
        unknown = [m for m in args.models if m not in MODEL_ORDER]
        if unknown:
            raise SystemExit(f"unknown models: {unknown}; allowed: {list(MODEL_ORDER)}")
        wanted = list(args.models)
        for model_id in MODEL_ORDER:
            settings.models[model_id]["enabled"] = model_id in wanted
        settings.enabled_models = tuple(m for m in MODEL_ORDER if m in wanted)
    if args.origins is not None:
        settings.walk_forward["max_origins"] = int(args.origins)
    if args.calibration:
        settings.calibration = str(args.calibration)
    if args.warning_probability is not None:
        settings.evaluation["warning_probability"] = float(args.warning_probability)
    return cfg, settings


def _print_summary(
    api: TrendReversalAPI, ohlcv: Optional[pd.DataFrame] = None
) -> None:
    prediction_count = len(api.predictions)
    outcome_count = len(api.outcomes)
    print(f"ledger predictions: {prediction_count}")
    print(f"ledger outcomes:    {outcome_count}")
    if prediction_count == 0:
        print("Untrained: no out-of-sample reversal forecast exists. Nothing is fabricated.")
        return
    latest = api.snapshot(ohlcv=ohlcv)
    print(f"latest origin:      {latest.get('timestamp')}")
    print(f"current trend:      {latest.get('trend')}")
    print(f"origin trend:       {latest.get('origin_trend')}")
    print(f"horizon:            {latest.get('horizon_label')} ({latest.get('horizon_bars')} bars)")
    print(f"expected direction: {latest.get('expected_direction')}")
    print(f"stage:              {latest.get('stage')}")
    print(f"risk class:         {latest.get('risk_class')}")
    print(f"P(reversal):        {_fmt(latest.get('prob_reversal'), 4)}")
    print(f"model confidence:   {_fmt(latest.get('model_confidence'), 4)}")
    print(f"model:              {latest.get('model')} ({latest.get('model_version')})")
    print("Directional probabilities are conditional on the origin trend; do not sum them:")
    for row in latest.get("directions", []):
        flag = "ACTIVE" if row["active"] else "inactive"
        print(
            f"  {row['transition']:<26} {_fmt(row['probability'], 4):>8}  "
            f"{flag}"
        )
    print("Probability set for this trend (mutually exclusive):", latest.get("probability_set"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="CSV or parquet candle file")
    parser.add_argument("--bars", type=int, default=None, help="use only the last N bars")
    parser.add_argument("--origins", type=int, default=None, help="cap forecast origins")
    parser.add_argument("--models", nargs="*", default=None, help="subset of model ids")
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--calibration", default=None, help="platt | isotonic | none")
    parser.add_argument("--warning-probability", type=float, default=None)
    parser.add_argument("--no-ledger", action="store_true", help="do not append to the ledger")
    parser.add_argument("--no-artifacts", action="store_true", help="do not write an experiment folder")
    parser.add_argument("--summary-only", action="store_true", help="print the existing ledger only")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing an experiment folder")
    args = parser.parse_args(argv)

    cfg, settings = _build_settings(args)
    data_path = Path(args.data)
    if args.summary_only:
        # Reading candles is still read-only: it lets the summary distinguish the
        # causal current trend from the trend stored at the ledger origin.
        summary_frame = None
        if data_path.exists():
            summary_frame, _ = load_ohlcv(data_path, cfg)
            if args.bars:
                summary_frame = summary_frame.tail(int(args.bars))
        _print_summary(TrendReversalAPI(settings=settings), summary_frame)
        return 0

    if not data_path.exists():
        raise SystemExit(f"data file not found: {data_path}")
    ohlcv, _ = load_ohlcv(data_path, cfg)
    if args.bars:
        ohlcv = ohlcv.tail(int(args.bars))
    print(f"loaded {len(ohlcv)} candles from {data_path}")

    started = time.monotonic()
    result = run_walk_forward(
        ohlcv,
        cfg=cfg,
        settings=settings,
        experiment_id=args.experiment_id,
        write_ledger=not args.no_ledger,
        write_artifacts=not args.no_artifacts,
        overwrite_artifacts=args.overwrite,
        progress=lambda message: print(f"  {message}"),
    )
    elapsed = time.monotonic() - started

    print(f"\nexperiment:     {result.experiment_id}")
    print(f"predictions:    {len(result.predictions)}")
    print(f"matured:        {len(result.outcomes)}")
    print(f"events:         {len(result.events)}")
    print(f"runtime:        {elapsed:.1f}s")
    print(f"detection rate: {_fmt(result.metadata.get('reversal_detection_rate'))}")
    if not result.metrics.empty:
        columns = [
            "model", "horizon_label", "trend", "n_matured", "precision", "recall",
            "f1", "roc_auc", "pr_auc", "brier", "ece", "fpr", "fnr",
            "avg_warning_lead_hours",
        ]
        available = [c for c in columns if c in result.metrics.columns]
        print("\nmetrics (matured OOS rows only):")
        print(result.metrics[available].to_string(index=False))
    else:
        print("\nno matured metrics available; none are fabricated")
    if result.metadata.get("failures"):
        print(f"\nfailures: {result.metadata['failures'][:5]}")
    if result.artifact_dir:
        print(f"artifacts: {result.artifact_dir}")
    if args.no_ledger or args.no_artifacts:
        print("summary-only run: no ledger or experiment was written")
    print("\nResearch only. Confirmation layer; no signal, forecast or risk setting changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
