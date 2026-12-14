#!/usr/bin/env python
"""run_expected_return.py - real walk-forward expected-return forecasts.

Runs the expected-return engine end to end on a candle file, exactly as the
**Expected Return Forecast** page's run action does, but without Streamlit:

* builds causal features and forward log-return targets for 1h/3h/6h/12h/24h;
* fits zero / Ridge / LightGBM / XGBoost / LightGBM-quantile models (and
  optional CatBoost + ensembles) at each refit origin;
* pairs every forecast with a horizon-aligned GARCH or HAR-RV sigma;
* issues forecasts every ``forecast_every_bars`` origin, then attaches matured
  outcomes separately;
* writes the immutable ledger and one self-describing experiment directory.

Nothing is overwritten.  A second invocation gets a new ``experiment_id`` and
appends to the ledger.

Honesty notes
-------------
* Every metric is out-of-sample and computed only on matured rows.
* The zero-return model is always reported; no skill claim is made unless the
  paired bootstrap interval excludes zero.
* The economic simulation is research-only and charges fees and slippage.
* If an optional library is missing, its model is reported as unavailable; no
  metric is fabricated.

Examples
--------
    python experiments/run_expected_return.py
    python experiments/run_expected_return.py --bars 40000 --origins 300
    # Land the final origin on the newest loaded candle, not up to 96 bars before it.
    python experiments/run_expected_return.py --bars 40000 --origins 200 --forecast-every 1
    python experiments/run_expected_return.py --models zero ridge lightgbm
    python experiments/run_expected_return.py --summary-only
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
from src.expected_return.api import ExpectedReturnAPI  # noqa: E402
from src.expected_return.config import (  # noqa: E402
    MODEL_ORDER,
    settings_from_config,
)
from src.expected_return.walk_forward import run_walk_forward  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "sincestart.parquet"


def _fmt(value: Any, digits: int = 5) -> str:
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
        wanted = [m for m in args.models if m in MODEL_ORDER]
        unknown = [m for m in args.models if m not in MODEL_ORDER]
        if unknown:
            raise SystemExit(f"unknown models: {unknown}; allowed: {list(MODEL_ORDER)}")
        if "zero" not in wanted:
            wanted.insert(0, "zero")
        for model_id in MODEL_ORDER:
            settings.models[model_id]["enabled"] = model_id in wanted
        settings.enabled_models = tuple(
            m for m in MODEL_ORDER if m in wanted
        )
    if args.origins:
        settings.walk_forward["max_origins"] = int(args.origins)
    # A catch-up run should be able to score the final candle.  The default 96-bar
    # cadence stops up to 24 h early, which looks like a stuck ledger even though
    # the data has moved on.  This override is recorded in the config hash.
    forecast_every = getattr(args, "forecast_every", None)
    if forecast_every:
        value = int(forecast_every)
        if value < 1:
            raise SystemExit("--forecast-every must be >= 1")
        settings.walk_forward["forecast_every_bars"] = value
    if args.volatility:
        settings.volatility["method"] = str(args.volatility)
    return cfg, settings


def _print_coverage(predictions: pd.DataFrame, outcomes: pd.DataFrame) -> None:
    if predictions.empty:
        print("  no predictions")
        return
    merged = predictions.merge(
        outcomes[["prediction_id", "matured"]], on="prediction_id", how="left"
    )
    rows = (
        merged.groupby(["model", "horizon_label"], dropna=False)
        .agg(predictions=("prediction_id", "size"), matured=("matured", "sum"))
        .reset_index()
    )
    for record in rows.to_dict("records"):
        print(
            f"  {record['model']:<18} {record['horizon_label']:>4}  "
            f"predictions={int(record['predictions']):>6}  "
            f"matured={int(record['matured']):>6}"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="CSV or parquet candle file")
    parser.add_argument("--bars", type=int, default=None, help="use only the last N bars")
    parser.add_argument("--origins", type=int, default=None, help="cap forecast origins")
    parser.add_argument(
        "--forecast-every",
        type=int,
        default=None,
        help="override the origin cadence in bars; use 1 to include the newest candle",
    )
    parser.add_argument("--models", nargs="*", default=None, help="subset of model ids")
    parser.add_argument("--volatility", default=None, help="har | garch | gjr_garch | auto")
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--no-ledger", action="store_true", help="do not append to the ledger")
    parser.add_argument("--no-artifacts", action="store_true", help="do not write an experiment dir")
    parser.add_argument("--summary-only", action="store_true", help="print the existing ledger only")
    args = parser.parse_args(argv)

    cfg, settings = _build_settings(args)
    if args.summary_only:
        api = ExpectedReturnAPI(settings)
        snapshots = api.latest_all()
        for snapshot in snapshots:
            print(snapshot.to_dict())
        return 0

    csv_path = Path(args.data)
    if not csv_path.exists():
        raise SystemExit(f"data file not found: {csv_path}")
    ohlcv, report = load_ohlcv(csv_path, cfg)
    if args.bars:
        ohlcv = ohlcv.tail(int(args.bars))
    print(
        f"loaded {len(ohlcv):,} bars from {csv_path} "
        f"({ohlcv.index[0]} .. {ohlcv.index[-1]})"
    )
    if report.n_duplicate_timestamps_removed:
        print(f"  loader removed {report.n_duplicate_timestamps_removed:,} duplicate timestamps")

    started = time.perf_counter()
    result = run_walk_forward(
        ohlcv,
        cfg=cfg,
        settings=settings,
        experiment_id=args.experiment_id,
        write_ledger=not args.no_ledger,
        write_artifacts=not args.no_artifacts,
        progress=lambda message: print(f"  .. {message}"),
    )
    elapsed = time.perf_counter() - started
    print(
        f"\nexperiment {result.experiment_id}: {result.n_predictions:,} predictions, "
        f"{result.n_outcomes:,} matured outcomes in {elapsed:.1f}s"
    )

    print("\n== Out-of-sample metrics (matured rows, primary horizon) ==")
    primary = result.metrics.loc[
        result.metrics["horizon_label"] == settings.primary_horizon
    ] if not result.metrics.empty else result.metrics
    if primary is None or primary.empty:
        print("  no matured rows")
    else:
        columns = [
            "model",
            "n",
            "mae",
            "rmse",
            "r2",
            "pearson",
            "spearman",
            "hit_rate",
            "mae_skill",
            "interval_coverage",
        ]
        frame = primary.loc[:, [c for c in columns if c in primary.columns]].copy()
        for column in frame.columns:
            if column not in {"model", "n"}:
                frame[column] = frame[column].map(lambda v: _fmt(v, 5))
        print(frame.to_string(index=False))

    print("\n== Horizon table (all models) ==")
    if result.metrics is not None and not result.metrics.empty:
        columns = ["horizon_label", "model", "n", "mae", "rmse", "hit_rate", "interval_coverage"]
        frame = result.metrics.loc[:, [c for c in columns if c in result.metrics.columns]].copy()
        for column in ("mae", "rmse", "hit_rate", "interval_coverage"):
            frame[column] = frame[column].map(lambda v: _fmt(v, 5))
        print(frame.to_string(index=False))

    print("\n== Coverage ==")
    _print_coverage(result.predictions, result.outcomes)

    print("\n== Volatility coverage (horizon-aligned sigma) ==")
    from src.expected_return.reporting import coverage_table

    coverage = coverage_table(result.joined, settings)
    if coverage is None or coverage.empty:
        print("  no volatility diagnostics")
    else:
        columns = [
            "model",
            "horizon_label",
            "mean_sigma_pct",
            "interval_coverage",
            "nominal_coverage",
            "gap",
            "sigma_method",
        ]
        print(
            coverage.loc[:, [c for c in columns if c in coverage.columns]].to_string(
                index=False
            )
        )

    print("\n== Research-only economic simulation (primary horizon) ==")
    from src.expected_return.evaluation import economic_simulation

    primary_joined = result.joined.loc[
        result.joined["horizon_label"] == settings.primary_horizon
    ]
    for model_id in sorted(primary_joined["model"].dropna().unique()):
        sim = economic_simulation(
            primary_joined, settings, model=str(model_id)
        )
        print(
            f"  {model_id:<18} trades={sim['n_trades']:>4} "
            f"hit={_fmt(sim['hit_rate'], 3)} "
            f"mean={_fmt(sim['mean_return_bps'], 2)}bps "
            f"cum={_fmt(sim['cumulative_log_return'], 4)} "
            f"mdd={_fmt(sim['max_drawdown'], 4)}"
        )
    print("  Not a profitability claim; positions overlap; no live trading.")

    print("\n== Failures ==")
    if not result.failures:
        print("  none")
    else:
        for failure in result.failures[:10]:
            print(f"  {failure}")
        print(f"  ... {max(0, len(result.failures) - 10)} more")

    if result.manifest.get("artifacts_dir"):
        print(f"\nartefacts: {result.manifest['artifacts_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
