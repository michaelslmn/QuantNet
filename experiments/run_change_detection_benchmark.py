#!/usr/bin/env python
"""
run_change_detection_benchmark.py - select detector parameters, then score BTC/USDT once.

The method this script exists to enforce is the boring one: **select on development data,
lock the parameters, then score the out-of-sample period exactly once.** Everything it prints
is either a development-selection number or an out-of-sample number, and the two are never
mixed in the same table.

Why it is split this way
------------------------
The obvious way to report a change detector on real data is precision/recall against some
notion of "a real change". On BTC/USDT there is no such ground truth: nobody knows the bar a
regime genuinely turned on, and inventing one from the same model you are evaluating would
make the score a measure of self-consistency. So this script reports only things that are
measurable without a label -- how many events, how often, how spread out, and how often they
land near an HMM regime transition -- and says plainly that no accuracy number exists.

What is measured
----------------
1. **Synthetic battery** (``--skip-synthetic`` to skip). Planted change points, so precision,
   recall, F1 and detection delay are all real. Parameters are selected on a development
   series whose change is planted inside the development region; the held-out score comes
   from a separate series whose change is planted after that region, and only the suffix
   from the boundary is scored.

2. **BTC/USDT 15m** (``--skip-real`` to skip). The last ``--oos-bars`` candles are the
   out-of-sample period, matching the HMM holdout. Parameters are selected on everything
   before it, using the HMM's *in-sample* labels as a proxy target -- which is legitimate
   here precisely because it is development data. The OOS period is then scored once, and
   with the HMM's genuinely out-of-sample holdout labels.

Examples
--------
    python experiments/run_change_detection_benchmark.py
    python experiments/run_change_detection_benchmark.py --fast
    python experiments/run_change_detection_benchmark.py --skip-synthetic --oos-bars 5000
    python experiments/run_change_detection_benchmark.py --input standardized_return
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.change_detection import (  # noqa: E402
    BOCPDParams,
    CUSUMParams,
    ChangeDetectionEngine,
    EngineParams,
    prepare_inputs,
)
from src.change_detection.synthetic import (  # noqa: E402
    SCENARIOS,
    run_benchmark,
)
from src.config import load_config  # noqa: E402
from src.data_loader import load_ohlcv  # noqa: E402

LOGGER = logging.getLogger("change_detection_benchmark")

TRADING_NOTE = "NOT MEASURED - this project has no trading layer."
# The engine already refuses to score against future bars; this is about the *report*, not
# the detector.
CAVEAT = (
    "No accuracy number is reported for BTC/USDT because the data has no ground truth for "
    "'a real change point'. Counts and rates below describe what the detectors do on this "
    "tape; they do not establish that the events they report are the events that mattered."
)

AGREEMENT_WINDOWS: Tuple[int, ...] = (0, 2, 8, 32, 96, 240)
CUSUM_PAIRS: Tuple[Tuple[float, float], ...] = ((3.0, 0.5), (5.0, 1.25), (8.0, 1.0))
BOCPD_THRESHOLDS: Tuple[float, ...] = (0.05, 0.10, 0.20)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def bootstrap_rate_ci(
    events: np.ndarray,
    block: int = 96,
    draws: int = 2000,
    seed: int = 11,
) -> Tuple[float, float, float]:
    """Moving-block bootstrap CI for an event rate.

    Bars are serially dependent -- a CUSUM that keeps re-arming produces events in clumps --
    so an IID bootstrap would report an interval far too narrow to be honest about. Blocks of
    96 bars are 24 hours at 15-minute resolution, long enough to span a typical clump.

    Returns ``(rate_per_1000_bars, low, high)``. The interval is over *blocks*, so with few
    blocks it is coarse; that coarseness is real and is not smoothed away.
    """
    events = np.asarray(events, dtype=bool)
    n = len(events)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    n_blocks = int(np.ceil(n / block))
    usable = n_blocks * block
    padded = np.concatenate([events, np.zeros(usable - n, dtype=bool)])
    blocks = padded.reshape(n_blocks, block)
    per_block = blocks.sum(axis=1)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_blocks, size=(draws, n_blocks))
    totals = per_block[picks].sum(axis=1)
    rates = totals / usable * 1000.0
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(events.sum() / n * 1000.0), float(low), float(high)


def _read_regime_labels(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["timestamp", "regime_key"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp")
    if frame.index.has_duplicates:
        frame = frame[~frame.index.duplicated(keep="last")]
    return frame.sort_index()


def _transitions(labels: pd.Series) -> np.ndarray:
    """Boolean per bar: the regime differs from the previous *labelled* bar.

    Computed on the labelled rows only, so a gap in coverage is not read as a change.
    """
    regime = labels["regime_key"].astype("string")
    out = regime.ne(regime.shift(1)) & regime.shift(1).notna()
    return out.fillna(False).to_numpy(dtype=bool)


def _event_positions(flags: np.ndarray, min_separation: int) -> np.ndarray:
    """Debounced event positions from a per-bar boolean alarm column.

    Takes the flags directly rather than a frame. An earlier version took the frame and read
    `change_status`, which meant asking for the CUSUM's own events silently returned the
    *joint* detector's events -- the column being debounced was ignored, so all three
    detectors reported the same event list.
    """
    positions = np.flatnonzero(np.asarray(flags, dtype=bool))
    kept: List[int] = []
    last = -(10**9)
    for position in positions:
        if min_separation > 0 and int(position) - last < min_separation:
            continue
        kept.append(int(position))
        last = int(position)
    return np.asarray(kept, dtype=int)


def _match_rate(events: np.ndarray, transitions: np.ndarray, tolerance: int) -> Tuple[int, int]:
    """How many transition bars have an event within ``tolerance`` bars."""
    if len(transitions) == 0:
        return 0, 0
    if len(events) == 0:
        return 0, int(transitions.sum())
    hits = 0
    for point in np.flatnonzero(transitions):
        if np.min(np.abs(events - int(point))) <= tolerance:
            hits += 1
    return hits, int(transitions.sum())


# --------------------------------------------------------------------------------------
# BTC/USDT
# --------------------------------------------------------------------------------------
def select_on_development(
    ohlcv: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    input_name: str,
    vol_window: int,
    tolerance: int,
    max_events_per_1000_bars: float,
    seed: int,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Grid-search on the development region only, then return the winner.

    Objective: maximise the share of HMM regime transitions that a confirmed change lands
    near, subject to a hard cap on the event rate. The cap is what stops the search from
    winning by widening the agreement window until every bar is an event -- without it,
    "recall" is trivially maximised by a detector that fires constantly.

    The HMM labels here are *in-sample* for this region. That is deliberate and is the only
    reason this is legitimate: any label may be used to choose parameters on development
    data, provided the out-of-sample period is scored afterwards without touching them.
    """
    dev_labels = labels.reindex(ohlcv.index)
    transitions = _transitions(dev_labels)
    prepared = prepare_inputs(ohlcv, vol_window=vol_window, inputs=(input_name,))

    rows: List[dict] = []
    best: Optional[Tuple[float, float, float, float, float]] = None
    for cusum_h, cusum_k in CUSUM_PAIRS:
        for threshold in BOCPD_THRESHOLDS:
            engine = ChangeDetectionEngine(
                EngineParams(
                    input_name=input_name,
                    cusum=CUSUMParams(h=cusum_h, k=cusum_k),
                    bocpd=BOCPDParams(change_threshold=threshold),
                )
            )
            online = engine.run(inputs=prepared)["online"]
            # Every candidate window is scored off this one detector run. A full run over the
            # full series costs about two minutes; re-running per window would make the
            # search impossible, and `reconfirm` is asserted equal to a full run.
            for window in AGREEMENT_WINDOWS:
                confirmed = engine.reconfirm(online, agreement_window_bars=window)
                flags = confirmed["joint_change_detected"].to_numpy(dtype=bool)
                events = _event_positions(flags, min_separation=12)
                rate = len(events) / len(confirmed) * 1000.0
                hits, total = _match_rate(events, transitions, tolerance)
                recall = hits / total if total else float("nan")
                rows.append(
                    {
                        "input_name": input_name,
                        "cusum_h": cusum_h,
                        "cusum_k": cusum_k,
                        "bocpd_threshold": threshold,
                        "agreement_window_bars": window,
                        "dev_events": len(events),
                        "dev_events_per_1000_bars": rate,
                        "dev_transitions": total,
                        "dev_transitions_matched": hits,
                        "dev_transition_recall": recall,
                        "within_rate_cap": rate <= max_events_per_1000_bars,
                        "selection_score": recall if rate <= max_events_per_1000_bars else -1.0,
                    }
                )
                LOGGER.info(
                    "dev %s h=%.2f k=%.2f thr=%.2f win=%-4d -> %6.2f events/1k, "
                    "recall %.3f%s",
                    input_name, cusum_h, cusum_k, threshold, window, rate,
                    recall if np.isfinite(recall) else float("nan"),
                    "" if rate <= max_events_per_1000_bars else "  (over cap)",
                )
                score = rows[-1]["selection_score"]
                if np.isfinite(score) and (best is None or score > best[0]):
                    best = (score, cusum_h, cusum_k, threshold, float(window))

    table = pd.DataFrame(rows)
    if best is None:
        raise SystemExit(
            "No parameter combination on the development region met the event-rate cap of "
            f"{max_events_per_1000_bars} per 1,000 bars. Either the cap is too tight for this "
            "series or the detectors are not usable on it. Refusing to lock parameters anyway."
        )
    _, cusum_h, cusum_k, threshold, window = best
    chosen = {
        "input_name": input_name,
        "cusum_h": float(cusum_h),
        "cusum_k": float(cusum_k),
        "bocpd_threshold": float(threshold),
        "agreement_window_bars": int(window),
        "vol_window": int(vol_window),
    }
    LOGGER.info("locked on development: %s", json.dumps(chosen, sort_keys=True))
    return chosen, table


def score_out_of_sample(
    ohlcv: pd.DataFrame,
    labels: pd.DataFrame,
    chosen: Dict[str, float],
    *,
    tolerance: int,
    seed: int,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Score the OOS period once, with the locked parameters. No selection happens here."""
    input_name = str(chosen["input_name"])
    prepared = prepare_inputs(
        ohlcv, vol_window=int(chosen["vol_window"]), inputs=(input_name,)
    )
    engine = ChangeDetectionEngine(
        EngineParams(
            input_name=input_name,
            agreement_window_bars=int(chosen["agreement_window_bars"]),
            cusum=CUSUMParams(h=float(chosen["cusum_h"]), k=float(chosen["cusum_k"])),
            bocpd=BOCPDParams(change_threshold=float(chosen["bocpd_threshold"])),
        )
    )
    online = engine.run(inputs=prepared)["online"]
    warmup = int(prepared.warmup_bars)
    scored = online.iloc[warmup:]
    oos_labels = labels.reindex(scored.index)
    transitions = _transitions(oos_labels)

    rows: List[dict] = []
    for detector, column in (
        ("cusum", "cusum_detected"),
        ("bocpd", "bocpd_detected"),
        ("joint", "joint_change_detected"),
    ):
        flags = scored[column].to_numpy(dtype=bool)
        events = _event_positions(flags, min_separation=12)
        rate, low, high = bootstrap_rate_ci(flags, seed=seed)
        hits, total = _match_rate(events, transitions, tolerance)
        rows.append(
            {
                "input_name": input_name,
                "detector": detector,
                "oos_bars": len(scored),
                "bars_flagged": int(flags.sum()),
                "share_of_bars_flagged": float(flags.mean()),
                "events_after_debounce": len(events),
                "events_per_1000_bars": rate,
                "events_per_1000_ci_low": low,
                "events_per_1000_ci_high": high,
                "hmm_transitions_in_window": total,
                "transitions_matched": hits,
                "transition_recall": (hits / total) if total else float("nan"),
                "median_gap_bars": (
                    float(np.median(np.diff(events))) if len(events) > 1 else float("nan")
                ),
                "min_gap_bars": (
                    float(np.min(np.diff(events))) if len(events) > 1 else float("nan")
                ),
            }
        )
        LOGGER.info("oos %-6s %s", detector, json.dumps(rows[-1], default=str))

    joint_events = _event_positions(
        scored["joint_change_detected"].to_numpy(dtype=bool), min_separation=12
    )
    events_frame = pd.DataFrame({"timestamp": scored.index[joint_events]})
    if not events_frame.empty:
        events_frame["hmm_regime"] = oos_labels.reindex(
            events_frame["timestamp"]
        )["regime_key"].to_numpy()
    return pd.DataFrame(rows), events_frame


# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_change_detection_benchmark.py",
        description=__doc__.split("Examples")[0].strip(),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None, help="YAML config (default: config/default.yaml)")
    p.add_argument("--out", default="outputs/change_detection",
                   help="directory for CSV/JSON/PNG artifacts")
    p.add_argument("--input", default=None,
                   help="detector input to use on real data "
                        "(default: change_detection.selection_input_name)")
    p.add_argument("--oos-bars", type=int, default=None,
                   help="out-of-sample candles at the tail (default: change_detection.oos.min_oos_bars)")
    p.add_argument("--tolerance", type=int, default=4,
                   help="bars within which an event counts as matching an HMM transition")
    p.add_argument("--max-events-per-1000", type=float, default=10.0,
                   help="development event-rate cap; without it the search can win by "
                        "widening the window until every bar is an event")
    p.add_argument("--seeds", type=int, default=None, help="synthetic seeds (default: config)")
    p.add_argument("--synthetic-bars", type=int, default=None)
    p.add_argument("--skip-synthetic", action="store_true")
    p.add_argument("--skip-real", action="store_true")
    p.add_argument("--fast", action="store_true",
                   help="small battery and a short development window, for a smoke run")
    p.add_argument("--dev-bars", type=int, default=None,
                   help="cap on development candles used for selection (default: all of them)")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    change = cfg.get("change_detection") or {}
    oos_cfg = dict(change.get("oos") or {})

    input_name = args.input or change.get("selection_input_name") or "log_return_1"
    vol_window = int(change.get("vol_window", 96))
    oos_bars = int(args.oos_bars or oos_cfg.get("min_oos_bars", 1000))
    seeds = int(args.seeds if args.seeds is not None else
                (change.get("benchmark") or {}).get("seeds", 5))
    synthetic_bars = int(args.synthetic_bars if args.synthetic_bars is not None else
                         (change.get("benchmark") or {}).get("synthetic_bars", 2000))

    if args.fast:
        seeds = 1
        synthetic_bars = 800
        oos_bars = min(oos_bars, 1000)
        args.dev_bars = 6000

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    # ---- 1. synthetic -----------------------------------------------------------
    synthetic_meta: Dict[str, object] = {"skipped": True}
    if not args.skip_synthetic:
        LOGGER.info("running the synthetic battery (%d seeds, %d bars)", seeds, synthetic_bars)
        bench = run_benchmark(
            inputs=tuple(change.get("benchmark", {}).get("inputs",
                      ("log_return_1", "realized_vol", "standardized_return"))),
            seeds=seeds,
            n_bars=synthetic_bars,
            cut=synthetic_bars // 2,
            development_fraction=float(
                (change.get("benchmark") or {}).get("development_fraction", 0.6)
            ),
        )
        path = out_dir / "synthetic_scores.csv"
        bench.summary.to_csv(path, index=False)
        written.append(path)
        path = out_dir / "synthetic_selected_parameters.json"
        path.write_text(
            json.dumps({"selected": bench.parameters, "locked": bench.locked},
                       indent=2, default=float),
            encoding="utf-8",
        )
        written.append(path)
        path = out_dir / "synthetic_metadata.json"
        path.write_text(json.dumps(bench.metadata, indent=2, default=float), encoding="utf-8")
        written.append(path)
        synthetic_meta = {"skipped": False, **bench.metadata}

    # ---- 2. BTC/USDT ------------------------------------------------------------
    real_meta: Dict[str, object] = {"skipped": True}
    if not args.skip_real:
        data_path = ROOT / str(oos_cfg.get(
            "data_path", "data/BTCUSDT_binance-futures_15m.parquet"
        ))
        LOGGER.info("loading %s", data_path)
        ohlcv, _ = load_ohlcv(str(data_path), cfg)
        if len(ohlcv) <= oos_bars:
            raise SystemExit(
                f"{data_path.name} has {len(ohlcv):,} candles, which does not leave a "
                f"development region once {oos_bars:,} are held out."
            )

        dev = ohlcv.iloc[: len(ohlcv) - oos_bars]
        oos = ohlcv.iloc[len(ohlcv) - oos_bars:]
        if args.dev_bars:
            dev = dev.iloc[-int(args.dev_bars):]
        LOGGER.info("development %s bars, out-of-sample %s bars",
                    f"{len(dev):,}", f"{len(oos):,}")

        # Two different label files, and mixing them up would quietly invalidate the split:
        # the development file is the HMM's in-sample fit, the holdout file its genuinely
        # out-of-sample predictions. The development path defaults to the sibling file rather
        # than being string-spliced from the holdout one.
        oos_labels_path = Path(str(
            oos_cfg.get("hmm_predictions_path", "outputs/real_futures/holdout_predictions.csv")
        ))
        dev_labels_path = Path(str(
            oos_cfg.get("hmm_development_predictions_path", oos_labels_path)
        ) if oos_cfg.get("hmm_development_predictions_path")
            else oos_labels_path.with_name("regime_predictions.csv")
        )
        dev_labels = _read_regime_labels(ROOT / dev_labels_path)
        oos_labels = _read_regime_labels(ROOT / oos_labels_path)
        LOGGER.info("development labels %s (%s rows), OOS labels %s (%s rows)",
                    dev_labels_path, f"{len(dev_labels):,}",
                    oos_labels_path, f"{len(oos_labels):,}")

        chosen, dev_table = select_on_development(
            dev, dev_labels, input_name=input_name, vol_window=vol_window,
            tolerance=args.tolerance, max_events_per_1000_bars=args.max_events_per_1000,
            seed=11,
        )
        path = out_dir / "btcusdt_development_selection.csv"
        dev_table.to_csv(path, index=False)
        written.append(path)

        scores, events = score_out_of_sample(
            oos, oos_labels, chosen, tolerance=args.tolerance, seed=11
        )
        path = out_dir / "btcusdt_oos_scores.csv"
        scores.to_csv(path, index=False)
        written.append(path)
        path = out_dir / "btcusdt_oos_events.csv"
        events.to_csv(index=False)
        written.append(path)

        path = out_dir / "locked_parameters.json"
        path.write_text(json.dumps({
            "input_name": input_name,
            "selected_on": "development region only",
            "parameters": chosen,
            "oos_bars": int(len(oos)),
            "oos_window": [str(oos.index[0]), str(oos.index[-1])],
            "tolerance_bars": int(args.tolerance),
            "max_events_per_1000_bars_development": float(args.max_events_per_1000),
            "trading_metrics": TRADING_NOTE,
            "caveat": CAVEAT,
        }, indent=2, default=float), encoding="utf-8")
        written.append(path)

        real_meta = {
            "skipped": False,
            "data_path": str(data_path),
            "input_name": input_name,
            "vol_window": vol_window,
            "development_bars": int(len(dev)),
            "oos_bars": int(len(oos)),
            "oos_window": [str(oos.index[0]), str(oos.index[-1])],
            "locked_parameters": chosen,
            "tolerance_bars": int(args.tolerance),
            "trading_metrics": TRADING_NOTE,
            "caveat": CAVEAT,
        }

    path = out_dir / "benchmark_metadata.json"
    path.write_text(
        json.dumps({"synthetic": synthetic_meta, "btcusdt": real_meta}, indent=2, default=float),
        encoding="utf-8",
    )
    written.append(path)

    if not args.quiet:
        print()
        print(f"[benchmark] {TRADING_NOTE}")
        print(f"[benchmark] {CAVEAT}")
        print("[benchmark] artifacts:")
        for item in written:
            print(f"    {item.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
