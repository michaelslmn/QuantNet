#!/usr/bin/env python
"""run_volatility_forecast.py - real walk-forward volatility forecast + artifacts.

What this does
--------------
Runs the volatility subsystem end to end on a real candle file, exactly as the
**Volatility Forecast** page's run action does, but without Streamlit: it validates
timestamp spacing, fits every enabled model at each refit, issues causal forecasts,
waits for outcomes to mature, scores only matured rows, and writes

* the append-only ledger (``ledger.parquet`` + ``evaluations.parquet``), and
* one experiment directory with the CSV exports and ``metadata.json``.

Nothing is overwritten.  A second invocation gets a new ``experiment_id`` and
appends to the ledger; the experiment directory is refused if it already exists
unless ``--overwrite`` is passed explicitly.

Honesty notes
-------------
* Every number printed here is an out-of-sample walk-forward statistic on the
  supplied candles.  It is a measurement of this fixture, not a benchmark of the
  models on crypto markets generally.
* The realised target is built from 15-minute squared log returns, a noisy proxy
  for latent variance.  QLIKE is used because it is consistent for variance and
  less sensitive to the noise in ``r^2`` than squared-error losses, but a low
  QLIKE does not mean a forecast is economically useful.  No PnL or trading
  metric is computed anywhere in this project.
* Paired improvements against the mandatory historical baseline need **both** a
  material relative gain and a block-bootstrap interval excluding zero.  A row
  with ``claim_improvement = False`` is reported as "not supported", never as a
  win.

Examples
--------
    python experiments/run_volatility_forecast.py
    python experiments/run_volatility_forecast.py --bars 8000 --origins 150
    # Refresh a stale page: one forecast at the newest loaded candle.
    python experiments/run_volatility_forecast.py --data data/sincestart.parquet --bars 40000 --latest
    python experiments/run_volatility_forecast.py --models historical har_rv
    python experiments/run_volatility_forecast.py --summary-only   # no artifacts
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config, load_config  # noqa: E402
from src.data_loader import load_ohlcv  # noqa: E402
from src.volatility.artifacts import write_experiment  # noqa: E402
from src.volatility.config import (  # noqa: E402
    MODEL_ORDER,
    settings_from_config,
)
from src.volatility.registry import available_models  # noqa: E402
from src.volatility.walk_forward import run_walk_forward  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "btcusdt_15m.csv"


def _peak_working_set_mb() -> Optional[float]:
    """Peak process working set, without adding a psutil dependency."""
    if sys.platform != "win32":  # pragma: no cover - this project runs on Windows
        return None
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return None
    return counters.PeakWorkingSetSize / (1024.0 * 1024.0)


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


def _print_primary_block(result, settings) -> None:
    primary = settings.primary_horizon
    bars = settings.primary_bars
    print(f"\n== Out-of-sample metrics, primary horizon {primary} ({bars} bars) ==")
    metrics = result.metrics
    if metrics.empty:
        print("no matured forecasts: nothing is scorable yet")
        return
    rows = metrics[metrics["horizon_label"] == primary].copy()
    if rows.empty:
        print(f"no scored rows at {primary}")
        return
    rows = rows.sort_values("qlike", na_position="last")
    print(
        f"{'model':16s} {'n':>4s} {'QLIKE':>8s} {'MAE(vol)':>11s} "
        f"{'RMSE(vol)':>11s} {'bias(vol)':>12s}"
    )
    for _, row in rows.iterrows():
        print(
            f"{str(row['model_id']):16s} {int(row['qlike_n']):4d} "
            f"{_fmt(row['qlike']):>8s} {_fmt(row['mae'], 7):>11s} "
            f"{_fmt(row['rmse'], 7):>11s} {_fmt(row['bias'], 8):>12s}"
        )


def _print_best_per_horizon(result, settings) -> None:
    print("\n== Best model per horizon (out-of-sample QLIKE, min samples enforced) ==")
    ranking = result.ranking
    if ranking is None or ranking.empty:
        print("ranking unavailable (not enough maturity or no metrics)")
        return
    order = [h.label for h in settings.horizons]
    for label in order:
        rows = ranking[ranking["horizon_label"] == label]
        if rows.empty:
            continue
        first = rows.sort_values("rank", na_position="last").iloc[0]
        if pd.isna(first.get("rank")):
            print(f"{label:>4s}: no eligible model ({first.get('reason')})")
            continue
        print(
            f"{label:>4s}: {str(first['model_id']):16s} "
            f"QLIKE={_fmt(first['qlike'])} n={int(first['n'])}"
        )


def _print_regime_effect(result) -> None:
    print("\n== Did the HMM regime features help? ==")
    joined = result.joined
    if joined.empty or "har_rv_regime" not in set(joined["model_id"]):
        print("regime model not present in this run")
        return
    metrics = result.metrics
    for label in ("1h", "3h", "6h", "12h", "24h"):
        plain = metrics[
            (metrics["horizon_label"] == label) & (metrics["model_id"] == "har_rv")
        ]
        regime = metrics[
            (metrics["horizon_label"] == label) & (metrics["model_id"] == "har_rv_regime")
        ]
        if plain.empty or regime.empty:
            continue
        delta = float(regime["qlike"].iloc[0] - plain["qlike"].iloc[0])
        verdict = "regime better" if delta < 0 else "plain HAR better"
        print(
            f"{label:>4s}: har_rv={_fmt(plain['qlike'].iloc[0])} "
            f"har_rv_regime={_fmt(regime['qlike'].iloc[0])} "
            f"delta={delta:+.4f} -> {verdict}"
        )


def _print_comparisons(result, settings) -> None:
    print("\n== Paired comparisons vs the historical baseline (circular block bootstrap) ==")
    comparisons = result.comparisons
    if comparisons is None or comparisons.empty:
        print("no paired comparison rows")
        return
    subset = comparisons[comparisons["horizon_label"] == settings.primary_horizon]
    if subset.empty:
        print(f"no paired rows at {settings.primary_horizon}")
        return
    print(
        f"{'model':16s} {'n':>4s} {'dQLIKE':>10s} {'rel':>8s} "
        f"{'CI low':>10s} {'CI high':>10s} {'claim':>9s}"
    )
    for _, row in subset.iterrows():
        print(
            f"{str(row['model_id']):16s} {int(row['n_pairs']):4d} "
            f"{_fmt(row['mean_delta_qlike'], 6):>10s} "
            f"{_fmt(row['relative_improvement'], 3):>8s} "
            f"{_fmt(row['ci_low'], 6):>10s} {_fmt(row['ci_high'], 6):>10s} "
            f"{'supported' if row['claim_improvement'] else 'not supported':>9s}"
        )


def _print_diagnostics(result, settings) -> None:
    meta = result.metadata
    print("\n== Data and leakage diagnostics ==")
    spacing = meta.get("spacing") or {}
    print(
        f"bars={meta['n_bars']} range={meta['data_start']} .. {meta['data_end']} "
        f"({settings.timeframe})"
    )
    print(
        f"spacing: {spacing.get('n_gaps', 0)} gap(s), "
        f"missing_bars={spacing.get('n_missing_bars', 0)}, ok={spacing.get('ok')}"
    )
    print(
        f"origins={meta['n_forecast_origins']} every {meta['forecast_every_bars']} bars, "
        f"refit every {meta['refit_every_bars']} bars, "
        f"origins_truncated={meta['origins_truncated_by_max_origins']}"
    )
    print(
        f"forecasts={meta['n_forecasts']} matured={meta['n_evaluations']} "
        f"immature={meta['n_immature']} failures={meta['n_failures']}"
    )
    regime = meta.get("regime") or {}
    print(f"regime provider enabled: {regime.get('enabled')} (filtered only)")
    if meta["n_failures"]:
        failures = result.failures
        detail = failures[["model_id", "message"]].head(5).to_dict("records")
        print(f"failures (first 5): {json.dumps(detail, default=str)}")


def _print_units(settings) -> None:
    print("== Units ==")
    print("target: RV(t,h) = sum_{i=1..h} r_{t+i}^2, r = one-bar log return")
    print("variance: fraction^2 (cumulative over h bars)")
    print("volatility: fraction; annualised = sqrt(per_bar_variance * "
          f"{settings.annualization_bars})")
    print(
        "horizons: "
        + ", ".join(f"{h.label}={h.bars} bars" for h in settings.horizons)
        + f"; primary={settings.primary_horizon}"
    )
    print("guardrails: volatility is risk/context only; no directional signals, no auto-leverage, contraction != breakout proof")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="OHLCV CSV/parquet")
    parser.add_argument("--bars", type=int, default=15000, help="most recent N bars to use")
    parser.add_argument("--origins", type=int, default=None, help="cap on forecast origins")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=f"model ids to run (default: all enabled); known: {', '.join(MODEL_ORDER)}",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="issue one forecast at the last closed candle instead of a walk-forward",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="score in memory and print, without writing the ledger or an experiment",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing experiment directory with the same id (rarely needed)",
    )
    args = parser.parse_args(argv)

    cfg = Config(load_config().as_dict())
    if args.origins is not None:
        cfg.set("volatility_forecast.walk_forward.max_origins", int(args.origins))
    settings = settings_from_config(cfg)

    models = list(args.models) if args.models else available_models(settings)
    unknown = [m for m in models if m not in MODEL_ORDER]
    if unknown:
        raise SystemExit(f"unknown model ids: {unknown}; known: {list(MODEL_ORDER)}")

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
    print(f"models: {models}")

    tracemalloc.start()
    if args.latest:
        from src.volatility.walk_forward import forecast_latest

        result = forecast_latest(
            frame,
            settings,
            cfg=cfg,
            model_ids=models,
            write_ledger=not args.summary_only,
        )
    else:
        result = run_walk_forward(
            frame,
            settings,
            cfg=cfg,
            model_ids=models,
            write_ledger=not args.summary_only,
        )
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - started

    _print_units(settings)
    _print_diagnostics(result, settings)
    _print_primary_block(result, settings)
    _print_best_per_horizon(result, settings)
    _print_regime_effect(result)
    _print_comparisons(result, settings)
    print("\n== Runtime ==")
    print(
        f"wall={elapsed:.1f}s engine={result.metadata['runtime_seconds']:.1f}s "
        f"tracemalloc_peak={peak / (1024 * 1024):.1f}MB "
        f"current={current / (1024 * 1024):.1f}MB "
        f"process_peak_ws={_fmt(_peak_working_set_mb(), 0)}MB"
    )

    if args.summary_only:
        print("\nsummary-only: no ledger or experiment written")
        return 0

    target = write_experiment(result, settings, cfg, overwrite=bool(args.overwrite))
    files = sorted(p.name for p in target.iterdir() if p.is_file())
    print(f"\n== Artifacts ==")
    print(f"experiment_id: {result.metadata['experiment_id']}")
    print(f"experiment dir: {target}")
    print(f"ledger: {settings.ledger_path()}")
    print(f"evaluations: {settings.evaluations_path()}")
    print(f"files ({len(files)}): {', '.join(files)}")
    ledger_write = result.metadata.get("ledger_write") or {}
    print(f"ledger append: {json.dumps(ledger_write, default=str)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
