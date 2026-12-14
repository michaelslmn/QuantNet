#!/usr/bin/env python
"""run_trend_intelligence.py - real walk-forward trend intelligence + artifacts.

What this does
--------------
Runs the trend subsystem end to end on a candle file, exactly as the **Trend
Intelligence** page's run action does, but without Streamlit:

* computes the causal indicator set and the 0-100 score;
* calibrates the five category cut points on training scores and freezes them;
* fits every enabled model at each refit origin, using only rows whose labels have
  matured (``fit_origin - h``);
* issues forecasts for every scheduled origin, then attaches outcomes separately;
* scores only matured out-of-sample rows and writes

  - the append-only ledger (``predictions.parquet`` + ``outcomes.parquet``), and
  - one experiment directory with CSV exports and ``metadata.json``.

Nothing is overwritten.  A second invocation gets a new ``experiment_id`` and
appends to the ledger.

Honesty notes
-------------
* Every number printed is an out-of-sample walk-forward statistic on the supplied
  candles.  It is a measurement of this fixture, not a claim about crypto markets
  generally.
* The score is a unitless index.  Predicting it accurately does not imply a
  profitable strategy; the trading diagnostics are labelled research and include
  costs and slippage.
* The HMM is an independent model.  Its incremental value is reported as a paired
  block-bootstrap difference, never as a significant win.
* If fewer than 1,000 out-of-sample points exist for a horizon, the actual count
  is printed.  The engine never fabricates coverage.

Examples
--------
    python experiments/run_trend_intelligence.py
    python experiments/run_trend_intelligence.py --bars 30000 --origins 800
    python experiments/run_trend_intelligence.py --models persistence lightgbm
    python experiments/run_trend_intelligence.py --summary-only
    python experiments/run_trend_intelligence.py --experiment-id <id> --refresh
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config, load_config  # noqa: E402
from src.data_loader import load_ohlcv  # noqa: E402
from src.trend_intelligence.api import TrendIntelligenceAPI  # noqa: E402
from src.trend_intelligence.config import (  # noqa: E402
    MODEL_ORDER,
    model_label,
    settings_from_config,
)
from src.trend_intelligence.refresh import refresh_predictions  # noqa: E402
from src.trend_intelligence.walk_forward import run_walk_forward  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "btcusdt_15m.csv"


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


def _print_metrics(result: Any) -> None:
    print("\n== Walk-forward metrics (matured out-of-sample rows) ==")
    if result.metrics.empty:
        print("  no matured rows")
        return
    columns = [
        "model",
        "horizon_label",
        "n_matured",
        "mae",
        "rmse",
        "r2",
        "spearman",
        "change_direction_accuracy",
        "category_accuracy",
        "direction_accuracy",
        "strength_event_accuracy",
        "strength_brier",
        "strength_ece",
    ]
    frame = result.metrics.loc[:, [c for c in columns if c in result.metrics.columns]].copy()
    for column in ("mae", "rmse", "r2", "spearman", "change_direction_accuracy",
                   "category_accuracy", "direction_accuracy", "strength_event_accuracy",
                   "strength_brier", "strength_ece"):
        if column in frame.columns:
            frame[column] = frame[column].map(lambda v: _fmt(v, 4))
    print(frame.to_string(index=False))


def _print_ranking(result: Any) -> None:
    print("\n== Best model per horizon (reporting only, by OOS MAE) ==")
    ranking = result.tables.get("ranking")
    if ranking is None or ranking.empty:
        print("  not enough matured rows per horizon")
        return
    for record in ranking.to_dict("records"):
        print(
            f"  {record['horizon_label']:>4}  {model_label(str(record['model'])):<24} "
            f"MAE={_fmt(record['mae'])}  RMSE={_fmt(record['rmse'])}  "
            f"R2={_fmt(record['r2'])}  n={int(record['n_matured'])}"
        )


def _print_coverage(result: Any) -> None:
    coverage = result.tables.get("coverage")
    print("\n== Out-of-sample coverage ==")
    if coverage is None or coverage.empty:
        print("  no predictions")
        return
    for record in coverage.to_dict("records"):
        flag = ">=1000" if record["meets_1000_oos"] else "below 1000"
        print(
            f"  {record['model']:<18} {record['horizon_label']:>4}  "
            f"predictions={int(record['n_predictions']):>6}  "
            f"matured={int(record['n_matured']):>6}  ({flag})"
        )
    if not bool(coverage["meets_1000_oos"].any()):
        print(
            "  NOTE: this run is a fixture / short-sample run; the brief's 1,000-point "
            "target was not reached for any horizon."
        )


def _print_hmm(result: Any) -> None:
    print("\n== Does the causal HMM add value? (paired block bootstrap) ==")
    table = result.comparisons
    if table is None or table.empty:
        print("  no paired comparisons available")
        return
    subset = table.loc[
        ((table["model_a"] == "lightgbm_regime") & (table["model_b"] == "lightgbm"))
        | ((table["model_a"] == "lightgbm_regime") & (table["model_b"] == "persistence"))
        | ((table["model_a"] == "lightgbm") & (table["model_b"] == "persistence"))
    ]
    if subset.empty:
        print("  the HMM-context model or its comparator was not run")
        return
    for record in subset.to_dict("records"):
        direction = "better" if float(record["difference_a_minus_b"]) < 0 else "worse"
        print(
            f"  {record['horizon_label']:>4} {record['model_a']:>16} vs "
            f"{record['model_b']:<12} {record['metric']:<15} "
            f"diff={_fmt(record['difference_a_minus_b'])} "
            f"[{_fmt(record['ci_low'])}, {_fmt(record['ci_high'])}] "
            f"n={int(record['n'])} -> A {direction}"
        )
    print(
        "  A negative difference means model A had the lower loss.  Intervals "
        "describe sampling uncertainty; no significance claim is made."
    )


def _print_diagnostics(result: Any) -> None:
    print("\n== Conditional trading diagnostics (research only, net of costs) ==")
    table = result.diagnostics
    if table is None or table.empty:
        print("  no directional forecasts matured")
        return
    subset = table.loc[table["condition"].isin(
        ["all directional forecasts", "predicted strong", "predicted weak"]
    )]
    for record in subset.to_dict("records"):
        print(
            f"  {record['horizon_label']:>4} {record['condition']:<28} "
            f"n={int(record['n_trades']):>5} win={_fmt(record['win_rate'], 3)} "
            f"net_exp={_fmt(record['net_expectancy'], 6)} PF={_fmt(record['profit_factor'], 2)} "
            f"Sortino={_fmt(record['sortino'], 2)} MDD={_fmt(record['max_drawdown'], 4)}"
        )
    print(
        "  Trades are hypothetical and overlap; costs and slippage are charged on both "
        "legs.  This is not a profitability claim and changes no existing signal."
    )


def _print_example(result: Any) -> None:
    print("\n== Example persisted predictions (last origin, primary horizon) ==")
    frame = result.predictions
    if frame.empty:
        return
    primary = result.metadata["horizons"].get("6h", 24)
    latest = frame.sort_values("timestamp").groupby("model").tail(1)
    subset = latest.loc[latest["horizon_bars"] == primary]
    if subset.empty:
        subset = latest
    columns = [
        "timestamp",
        "model",
        "horizon_label",
        "btc_price",
        "predicted_score",
        "predicted_direction",
        "predicted_category",
        "prob_strengthening",
        "prob_weakening",
        "prob_continuation",
        "prob_reversal",
        "prob_ranging",
        "forecast_uncertainty",
    ]
    view = subset.loc[:, [c for c in columns if c in subset.columns]].copy()
    for column in view.columns:
        if view[column].dtype != object:
            view[column] = view[column].map(lambda v: _fmt(v, 4))
    print(view.to_string(index=False))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="OHLCV CSV/parquet")
    parser.add_argument(
        "--bars", type=int, default=0, help="most recent N bars (0 = all available)"
    )
    parser.add_argument("--origins", type=int, default=None, help="cap on forecast origins")
    parser.add_argument("--initial-train", type=int, default=None, help="override initial_train_bars")
    parser.add_argument("--refit-every", type=int, default=None, help="override refit_every_bars")
    parser.add_argument("--forecast-every", type=int, default=None, help="override forecast_every_bars")
    parser.add_argument("--max-train", type=int, default=None, help="override max_train_bars")
    parser.add_argument(
        "--window",
        choices=["expanding", "fixed"],
        default=None,
        help="training window mode (fixed requires --max-train)",
    )
    parser.add_argument("--no-regime", action="store_true", help="disable the HMM context model")
    parser.add_argument("--experiment-id", default=None, help="explicit experiment id")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=f"model ids to run (default: all enabled); known: {', '.join(MODEL_ORDER)}",
    )
    parser.add_argument("--summary-only", action="store_true", help="score in memory without writing")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing experiment dir")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help=(
            "extend an existing experiment with newly arrived candles using its saved "
            "model bundle (predict-only, no refit); use --experiment-id to choose it"
        ),
    )
    args = parser.parse_args(argv)

    cfg = Config(load_config().as_dict())
    # A predict-only refresh uses the settings stored in the bundle, so applying
    # walk-forward overrides here would only create a spurious hash mismatch.
    if not args.refresh:
        if args.origins is not None:
            cfg.set("trend_intelligence.walk_forward.max_origins", int(args.origins))
        if args.initial_train is not None:
            cfg.set("trend_intelligence.walk_forward.initial_train_bars", int(args.initial_train))
        if args.refit_every is not None:
            cfg.set("trend_intelligence.walk_forward.refit_every_bars", int(args.refit_every))
        if args.forecast_every is not None:
            cfg.set("trend_intelligence.walk_forward.forecast_every_bars", int(args.forecast_every))
        if args.max_train is not None:
            cfg.set("trend_intelligence.walk_forward.max_train_bars", int(args.max_train))
        if args.window is not None:
            cfg.set("trend_intelligence.walk_forward.train_window", args.window)
        if args.no_regime:
            cfg.set("trend_intelligence.regime.enabled", False)
    settings = settings_from_config(cfg)

    if args.refresh:
        started = time.perf_counter()
        frame, report = load_ohlcv(args.data, cfg)
        if report is not None and getattr(report, "warnings", None):
            print(f"loader warnings: {report.warnings}")
        if args.bars:
            print(
                "note: --bars is ignored for a predict-only refresh; the experiment's "
                "own window is used so positional targets stay aligned"
            )
        print(
            f"data: {Path(args.data).name} {len(frame):,} bars "
            f"{frame.index[0]} .. {frame.index[-1]}"
        )
        try:
            refresh = refresh_predictions(
                frame,
                cfg=cfg,
                settings=settings,
                experiment_id=args.experiment_id,
                write_ledger=not args.summary_only,
                progress=lambda message: print(f"  .. {message}"),
            )
        except Exception as exc:  # noqa: BLE001 - report and exit non-zero
            print(f"refresh failed: {type(exc).__name__}: {exc}")
            return 2
        print("\n== Predict-only refresh ==")
        print(f"  experiment:      {refresh.experiment_id}")
        print(f"  window start:    {refresh.data_start}")
        print(f"  previous origin: {refresh.previous_origin}")
        print(f"  last candle:     {refresh.last_candle}")
        print(f"  latest origin:   {refresh.latest_origin or refresh.previous_origin}")
        print(
            f"  appended:        {refresh.new_origins:,} origins, "
            f"{refresh.new_predictions:,} predictions, "
            f"{refresh.new_outcomes:,} newly matured outcomes"
        )
        print(f"  models:          {refresh.models}")
        print(f"  note:            {refresh.note}")
        for warning in refresh.warnings:
            print(f"  warning:         {warning}")
        if refresh.new_predictions == 0 and refresh.new_outcomes == 0:
            print("  nothing to append")
        print(f"\n  wall={time.perf_counter() - started:.1f}s")
        if args.summary_only:
            print("  summary-only: no ledger written")
        return 0

    models = list(args.models) if args.models else list(settings.enabled_models)
    unknown = [m for m in models if m not in MODEL_ORDER]
    if unknown:
        raise SystemExit(f"unknown model ids: {unknown}; known: {list(MODEL_ORDER)}")
    if "persistence" not in models:
        print("warning: the persistence baseline is not enabled; comparisons will be limited")
    settings.enabled_models = tuple(models)
    for model_id in MODEL_ORDER:
        if model_id in settings.models:
            settings.models[model_id]["enabled"] = model_id in models
    if args.no_regime:
        settings.regime["enabled"] = False

    started = time.perf_counter()
    frame, report = load_ohlcv(args.data, cfg)
    if report is not None and getattr(report, "warnings", None):
        print(f"loader warnings: {report.warnings}")
    if args.bars and len(frame) > args.bars:
        frame = frame.tail(int(args.bars)).copy()
    print(
        f"data: {Path(args.data).name} {len(frame):,} bars "
        f"{frame.index[0]} .. {frame.index[-1]}"
    )
    print(f"models: {models}")
    print(
        f"walk-forward: initial_train={settings.walk_forward['initial_train_bars']} "
        f"refit_every={settings.walk_forward['refit_every_bars']} "
        f"forecast_every={settings.walk_forward['forecast_every_bars']} "
        f"window={settings.walk_forward['train_window']} "
        f"max_train={settings.walk_forward['max_train_bars']}"
    )

    result = run_walk_forward(
        frame,
        cfg=cfg,
        settings=settings,
        experiment_id=args.experiment_id,
        write_ledger=not args.summary_only,
        write_artifacts=not args.summary_only,
        max_origins=args.origins,
        overwrite_artifacts=bool(args.overwrite),
        progress=lambda message: print(f"  .. {message}"),
    )
    elapsed = time.perf_counter() - started

    _print_metrics(result)
    _print_ranking(result)
    _print_coverage(result)
    _print_hmm(result)
    _print_diagnostics(result)
    _print_example(result)

    print("\n== Runtime ==")
    print(
        f"wall={elapsed:.1f}s engine={result.metadata['runtime_seconds']:.1f}s "
        f"segments={result.metadata['n_segments']} "
        f"origins={result.metadata['n_origins']}"
    )
    if result.metadata["failures"]:
        print(f"\n== Failures ({len(result.metadata['failures'])}) ==")
        for failure in result.metadata["failures"][:20]:
            print(
                f"  segment {failure.get('segment')} {failure.get('model')}: "
                f"{failure.get('error')}"
            )

    if args.summary_only:
        print("\nsummary-only: no ledger or experiment written")
        return 0

    print("\n== Artifacts ==")
    print(f"  experiment: {result.experiment_id}")
    print(f"  directory:  {result.artifact_dir}")
    api = TrendIntelligenceAPI(cfg=cfg, settings=settings)
    snapshot = api.snapshot(horizon=settings.primary_horizon, last_candle_timestamp=frame.index[-1])
    print(
        f"  API {settings.primary_horizon}: score={_fmt(snapshot['trend_strength_score'], 2)} "
        f"direction={snapshot['trend_direction']} category={snapshot['trend_strength_category']} "
        f"P(cont)={_fmt(snapshot['prob_continuation'], 3)} "
        f"stale={snapshot['stale']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
