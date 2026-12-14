#!/usr/bin/env python
"""run_pelt_benchmark.py - select PELT parameters, then score them once, offline and causal.

Method
------
The same discipline as ``run_change_detection_benchmark.py``: **select on development data,
lock the parameters, score the held-out period exactly once.** PELT has no "alarm" -- it
segments -- so the reported quantities are precision/recall/F1 against *planted* change points
on synthetic data, plus detection delay for the causal walk. On BTC/USDT there is no ground
truth for "a real change point", so nothing is scored there; only counts, rates and how often
PELT lands near an HMM regime transition are reported, and those are explicitly described as
descriptive, not accuracy.

What the synthetic battery exercises
------------------------------------
A mean shift, a **variance** shift (mean unchanged), a **distribution/tail** shift (means and
variances equal, shape differs), two **nearby** changes inside one window, a **high-noise** shift
that is small relative to the noise, **short segments** near the minimum size, and a
**stationary** series with nothing to find. The stationary case is scored for its false-alarm
rate and is never selected on -- optimising F1 on the shift scenarios alone would reward a
detector that screams on clean data.

Offline vs causal
-----------------
Offline segments the whole window at once and is retrospective; its breakpoint positions are
scored directly. The causal walk is scored on its *latest-estimated* breakpoint, and its
detection delay (when a window existed that revealed the breakpoint, minus when the breakpoint
is estimated to sit) is reported separately, because a causal detector that finds the right
place but only long after the fact is not the same tool as one that finds it promptly.

Examples
--------
    python experiments/run_pelt_benchmark.py
    python experiments/run_pelt_benchmark.py --fast
    python experiments/run_pelt_benchmark.py --skip-real --seeds 3
    python experiments/run_pelt_benchmark.py --skip-synthetic --input standardized_return

Artifacts are written beneath ``--out`` in a timestamped experiment directory and an existing
directory is never overwritten: a second run writes a new one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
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
    PELTDetector,
    PELTParams,
    available_cost_models,
    compare_with_cusum_bocpd,
    prepare_inputs,
)
from src.change_detection.synthetic import score_detections  # noqa: E402
from src.change_detection.features import INPUT_NAMES  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data_loader import load_ohlcv  # noqa: E402

LOGGER = logging.getLogger("pelt_benchmark")

TRADING_NOTE = "NOT MEASURED - this project has no trading layer."
CAVEAT = (
    "No accuracy number is reported for BTC/USDT: the data has no ground truth for 'a real "
    "change point'. Counts and rates describe what PELT does on this tape and how often it "
    "agrees with CUSUM/BOCPD; they do not establish that the breakpoints it reports are the "
    "ones that mattered. Agreement between detectors is consistency, not correctness."
)
MATCH_TOLERANCE_BARS = 8

#: Scenario names and their planted change points (in bars). ``cut`` is the first change.
SCENARIOS = (
    "stationary",
    "mean_shift",
    "variance_shift",
    "distribution_shift",
    "nearby_changes",
    "high_noise",
    "short_segments",
)
WITH_CHANGE = tuple(s for s in SCENARIOS if s != "stationary")


# --------------------------------------------------------------------------------------
# Synthetic scenarios
# --------------------------------------------------------------------------------------
def make_scenario(name: str, seed: int, n: int = 2000, cut: int = 1000) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """``(values, planted_change_points)`` for one PELT scenario.

    Everything is drawn i.i.d. from a single distribution per segment so the only thing that
    moves between segments is that distribution; a change in autocorrelation would confound a
    mean-shift cost with a shape cost and make a "miss" ambiguous.
    """
    rng = np.random.default_rng(seed)
    if name == "stationary":
        return rng.normal(0.0, 1.0, n), ()
    if name == "mean_shift":
        return np.concatenate([rng.normal(0, 1, cut), rng.normal(2.5, 1, n - cut)]), (cut,)
    if name == "variance_shift":
        # Mean identical on both sides: only a variance-sensitive cost can see this.
        return np.concatenate([rng.normal(0, 0.3, cut), rng.normal(0, 3.0, n - cut)]), (cut,)
    if name == "distribution_shift":
        # Same mean, same variance, different shape (heavy tails): an l2 cost is blind here.
        left = rng.normal(0, 1, cut)
        right = rng.standard_t(3, n - cut) / np.sqrt(3.0)
        return np.concatenate([left, right]), (cut,)
    if name == "nearby_changes":
        span = 40
        return (
            np.concatenate([
                rng.normal(0, 1, cut),
                rng.normal(2.0, 1, span),
                rng.normal(-1.0, 1, n - cut - span),
            ]),
            (cut, cut + span),
        )
    if name == "high_noise":
        # A one-sd shift buried in three-sd noise.
        return np.concatenate([rng.normal(0, 3, cut), rng.normal(1.5, 3, n - cut)]), (cut,)
    if name == "short_segments":
        seg = 60
        return (
            np.concatenate([
                rng.normal(0, 1, cut - seg),
                rng.normal(2.0, 1, seg),
                rng.normal(0, 1, seg),
                rng.normal(2.0, 1, n - cut - seg),
            ]),
            (cut - seg, cut, cut + seg),
        )
    raise ValueError(f"unknown scenario {name!r}")


def _series_frame(values: np.ndarray) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(values), freq="15min", tz="UTC")
    return pd.DataFrame({"value": np.asarray(values, dtype="float64")}, index=index)


# --------------------------------------------------------------------------------------
# Scoring helpers
# --------------------------------------------------------------------------------------
def _causal_detection_delay(events: Optional[pd.DataFrame], change_points: Sequence[int], tolerance: int) -> float:
    """Median bars between a breakpoint's estimate and the walk that revealed it.

    Matches each planted change to the nearest tracked event; only events whose estimate lands
    within ``tolerance`` contribute, so the number is not diluted by unmatched events.
    """
    if events is None or not len(events):
        return float("nan")
    est = events["latest_estimated_index"].to_numpy(dtype=float)
    delay = events["detection_delay_bars"].to_numpy(dtype=float)
    if est.size == 0:
        return float("nan")
    delays: List[float] = []
    for point in change_points:
        j = int(np.argmin(np.abs(est - point)))
        if abs(est[j] - point) <= tolerance and np.isfinite(delay[j]):
            delays.append(float(delay[j]))
    return float(np.median(delays)) if delays else float("nan")


def _offline_positions(detector_result) -> np.ndarray:
    frame = detector_result.breakpoints
    return frame["bar_index"].to_numpy(dtype=int) if len(frame) else np.asarray([], dtype=int)


def _causal_positions(events: Optional[pd.DataFrame]) -> np.ndarray:
    if events is None or not len(events):
        return np.asarray([], dtype=int)
    return events["latest_estimated_index"].to_numpy(dtype=int)


def run_detector_on_series(
    values: np.ndarray,
    params: PELTParams,
    *,
    mode: str,
) -> Tuple[np.ndarray, Optional[pd.DataFrame], float]:
    """Run one PELT configuration over a bare value series.

    Returns ``(positions, causal_events, runtime_ms)``. ``positions`` are the bar indices the
    detector reports (offline breakpoints or causal latest estimates).
    """
    frame = _series_frame(values)
    detector = PELTDetector(params)
    if mode == "offline":
        result = detector.offline(frame)
        return _offline_positions(result), None, float(result.runtime_ms)
    result = detector.causal(frame)
    return _causal_positions(result.events), result.events, float(result.runtime_ms)


def _score_one(
    values: np.ndarray,
    change_points: Sequence[int],
    params: PELTParams,
    *,
    mode: str,
    evaluate_from: int,
) -> Dict[str, float]:
    positions, events, runtime = run_detector_on_series(values, params, mode=mode)
    score = score_detections(
        positions, change_points, len(values), tolerance=MATCH_TOLERANCE_BARS,
        evaluate_from=evaluate_from,
    )
    row = score.as_row()
    row["runtime_ms"] = runtime
    row["detection_delay_bars"] = (
        _causal_detection_delay(events, change_points, MATCH_TOLERANCE_BARS)
        if mode == "causal"
        else float("nan")
    )
    return row


# --------------------------------------------------------------------------------------
# Synthetic: select then score
# --------------------------------------------------------------------------------------
def _penalty_grid(fast: bool, include_rbf: bool = False) -> Tuple[Tuple[str, float, int], ...]:
    """(cost_model, penalty, min_size) candidates. Small on purpose.

    rbf is opt-in because it is O(n^2) in ruptures: ~3s per fit on 1200 bars against
    ~0.4s for l2, which makes a full rbf grid cost over twenty minutes on its own.
    """
    models = ("l2", "rbf") if include_rbf else ("l2",)
    if fast:
        models = ("l2",)
        penalties = (3.0, 10.0, 30.0, 80.0)
        min_sizes = (24,)
    else:
        penalties = (3.0, 5.0, 10.0, 20.0, 40.0, 80.0)
        min_sizes = (24, 48)
    return tuple(
        (model, penalty, min_size)
        for model in models
        for penalty in penalties
        for min_size in min_sizes
    )


def select_on_synthetic(
    *,
    seeds: int,
    n_bars: int,
    cut: int,
    development_fraction: float,
    fast: bool,
    max_false_alarm_rate: float,
    include_rbf: bool = False,
) -> Tuple[PELTParams, pd.DataFrame]:
    """Coordinate-grid selection on the development split only. Returns ``(params, table)``.

    The objective is the mean offline F1 across the change scenarios, with *any* candidate whose
    stationary false-alarm rate exceeds the cap disqualified outright. Selection is on the
    offline mode because it is the cleaner signal; the locked parameters are then scored in both
    modes on held-out data.
    """
    development_cut = int(cut * development_fraction)
    rows: List[dict] = []
    best: Optional[Tuple[float, PELTParams]] = None

    for cost_model, penalty, min_size in _penalty_grid(fast):
        params = PELTParams(
            feature=("value",), cost_model=cost_model, penalty=float(penalty),
            min_size=int(min_size), jump=5,
        )
        f1s: List[float] = []
        for scenario_name in WITH_CHANGE:
            for seed in range(seeds):
                values, cps = make_scenario(scenario_name, seed=1000 + seed, n=n_bars, cut=development_cut)
                scores = _score_one(values, cps, params, mode="offline", evaluate_from=0)
                if np.isfinite(scores["f1"]):
                    f1s.append(scores["f1"])
        mean_f1 = float(np.mean(f1s)) if f1s else 0.0

        fa_rates: List[float] = []
        for seed in range(seeds):
            values, cps = make_scenario("stationary", seed=1000 + seed, n=n_bars, cut=development_cut)
            scores = _score_one(values, cps, params, mode="offline", evaluate_from=0)
            if np.isfinite(scores["false_alarm_rate"]):
                fa_rates.append(scores["false_alarm_rate"])
        fa_rate = float(np.mean(fa_rates)) if fa_rates else float("nan")
        over_cap = not np.isfinite(fa_rate) or fa_rate > max_false_alarm_rate
        selection_score = -1.0 if over_cap else mean_f1

        rows.append({
            "cost_model": cost_model,
            "penalty": float(penalty),
            "min_size": int(min_size),
            "development_mean_f1": mean_f1,
            "stationary_false_alarm_rate": fa_rate,
            "within_false_alarm_cap": not over_cap,
            "selection_score": selection_score,
        })
        LOGGER.info(
            "select %-4s pen=%-5.1f min=%-3d -> dev F1 %.3f, FA/bar %.4f%s",
            cost_model, penalty, min_size, mean_f1, fa_rate,
            "" if not over_cap else "  (over FA cap)",
        )
        if not over_cap and (best is None or selection_score > best[0]):
            best = (selection_score, params)

    if best is None:
        raise SystemExit(
            f"No PELT configuration met the stationary false-alarm cap of "
            f"{max_false_alarm_rate} per bar. Refusing to lock parameters on a detector that "
            "cannot stay quiet when nothing changed."
        )
    return best[1], pd.DataFrame(rows)


def score_synthetic_held_out(
    params: PELTParams,
    *,
    seeds: int,
    n_bars: int,
    cut: int,
    development_fraction: float,
) -> pd.DataFrame:
    """Score the locked parameters on the held-out suffix, offline and causal."""
    development_cut = int(cut * development_fraction)
    rows: List[dict] = []
    for mode in ("offline", "causal"):
        for scenario_name in SCENARIOS:
            for seed in range(seeds):
                values, cps = make_scenario(scenario_name, seed=1000 + seed, n=n_bars, cut=cut)
                scores = _score_one(values, cps, params, mode=mode, evaluate_from=development_cut)
                rows.append({
                    "mode": mode,
                    "scenario": scenario_name,
                    "seed": seed,
                    "cost_model": params.cost_model,
                    "penalty": float(params.penalty),
                    "min_size": int(params.min_size),
                    "planted_change_points": len(cps),
                    "evaluate_from_bar": development_cut,
                    **scores,
                })
    frame = pd.DataFrame(rows)
    if len(frame):
        # `score_detections` reports `median_delay_bars` = |estimate - change|; keep it,
        # and add the causal-specific `detection_delay_bars` above.
        LOGGER.info("held-out synthetic rows: %d", len(frame))
    return frame


def summarise_synthetic(frame: pd.DataFrame) -> pd.DataFrame:
    if not len(frame):
        return frame
    return (
        frame.groupby(["mode", "scenario"], dropna=False)
        .agg(
            seeds=("seed", "count"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_f1=("f1", "mean"),
            median_estimate_delay_bars=("median_delay_bars", "median"),
            median_detection_delay_bars=("detection_delay_bars", "median"),
            mean_false_alarm_rate=("false_alarm_rate", "mean"),
            mean_alarms=("alarms_total", "mean"),
            mean_runtime_ms=("runtime_ms", "mean"),
        )
        .reset_index()
        .sort_values(["mode", "scenario"])
    )


# --------------------------------------------------------------------------------------
# BTC/USDT: select on development, score out-of-sample once
# --------------------------------------------------------------------------------------
def _read_regime_labels(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["timestamp", "regime_key"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).set_index("timestamp")
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame.sort_index()


def _transitions(labels: pd.Series) -> np.ndarray:
    regime = labels["regime_key"].astype("string")
    out = regime.ne(regime.shift(1)) & regime.shift(1).notna()
    return out.fillna(False).to_numpy(dtype=bool)


def _match_rate(events: np.ndarray, transitions: np.ndarray, tolerance: int) -> Tuple[int, int]:
    if len(transitions) == 0:
        return 0, 0
    if len(events) == 0:
        return 0, int(transitions.sum())
    hits = int(np.sum([np.min(np.abs(events - int(p))) <= tolerance for p in np.flatnonzero(transitions)]))
    return hits, int(transitions.sum())


def select_on_development(
    frame: pd.DataFrame,
    labels: pd.DataFrame,
    inputs: pd.DataFrame,
    *,
    cost_model: str,
    min_size: int,
    volatility_features: Sequence[str],
    tolerance: int,
    max_events_per_1000_bars: float,
) -> Tuple[float, pd.DataFrame]:
    """Pick the penalty maximising transition-recall subject to an event-rate cap."""
    transitions = _transitions(labels)
    n_bars = len(inputs)
    rows: List[dict] = []
    best: Optional[Tuple[float, float]] = None
    for penalty in (5.0, 10.0, 20.0, 30.0, 50.0, 80.0, 120.0):
        params = PELTParams(
            feature=tuple(volatility_features), cost_model=cost_model,
            penalty=float(penalty), min_size=int(min_size), jump=5,
        )
        seg = PELTDetector(params).offline(inputs)
        events = seg.breakpoints["bar_index"].to_numpy(dtype=int)
        rate = len(events) / max(n_bars, 1) * 1000.0
        hits, total = _match_rate(events, transitions, tolerance)
        recall = hits / total if total else float("nan")
        over_cap = rate > max_events_per_1000_bars
        score = recall if (np.isfinite(recall) and not over_cap) else -1.0
        rows.append({
            "cost_model": cost_model,
            "penalty": float(penalty),
            "min_size": int(min_size),
            "development_events": len(events),
            "development_events_per_1000_bars": rate,
            "development_transitions": total,
            "development_transitions_matched": hits,
            "development_transition_recall": recall,
            "within_rate_cap": not over_cap,
            "selection_score": score,
        })
        LOGGER.info(
            "btc select %-4s pen=%-6.1f -> %6.2f events/1k, transition recall %.3f%s",
            cost_model, penalty, rate, recall if np.isfinite(recall) else float("nan"),
            "" if not over_cap else "  (over cap)",
        )
        if score >= 0 and (best is None or score > best[0]):
            best = (score, float(penalty))
    if best is None:
        raise SystemExit(
            f"No penalty met the development event-rate cap of {max_events_per_1000_bars} per "
            "1,000 bars. Refusing to lock parameters."
        )
    return best[1], pd.DataFrame(rows)


def score_out_of_sample(
    ohlcv: pd.DataFrame,
    labels: pd.DataFrame,
    prepared,
    warmup: int,
    *,
    oos_bars: int,
    cost_model: str,
    penalty: float,
    min_size: int,
    feature: str,
    tolerance: int,
    matching_window_bars: int,
    causal_window: int,
    causal_eval_freq: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score the locked configuration once on the OOS slice, and compare to CUSUM/BOCPD.

    Everything is kept in *absolute* prepared-index space so the bar distances handed to the
    comparison helper are comparable across detectors. Returns
    ``(scores, offline_breakpoints, causal_events, comparison)``.
    """
    inputs = prepared.frame
    analyzed = inputs.iloc[warmup:]
    oos_start = max(len(inputs) - oos_bars, warmup) - warmup
    oos_labels = labels.reindex(analyzed.index)
    transitions = _transitions(oos_labels)
    params = PELTParams(
        feature=(feature,), cost_model=cost_model, penalty=float(penalty),
        min_size=int(min_size), jump=5, window_length=int(causal_window),
        eval_frequency=int(causal_eval_freq), matching_window_bars=int(matching_window_bars),
    )

    offline = PELTDetector(params).offline(analyzed)
    offline_bp = offline.breakpoints
    if len(offline_bp):
        offline_bp = offline_bp[offline_bp["bar_index"] >= oos_start].reset_index(drop=True)
    offline_pos = offline_bp["bar_index"].to_numpy(dtype=int) if len(offline_bp) else np.asarray([], dtype=int)

    causal_result = PELTDetector(params).causal(analyzed)
    causal_events = causal_result.events
    if len(causal_events):
        causal_events = causal_events[causal_events["latest_estimated_index"] >= oos_start].reset_index(drop=True)
    causal_pos = (
        causal_events["latest_estimated_index"].to_numpy(dtype=int)
        if len(causal_events) else np.asarray([], dtype=int)
    )

    rows: List[dict] = []
    for mode, positions in (("offline", offline_pos), ("causal", causal_pos)):
        hits, total = _match_rate(positions, transitions, tolerance)
        rows.append({
            "mode": mode,
            "cost_model": cost_model,
            "penalty": float(penalty),
            "min_size": int(min_size),
            "oos_bars": int(len(analyzed)),
            "events": int(len(positions)),
            "events_per_1000_bars": len(positions) / max(len(analyzed), 1) * 1000.0,
            "hmm_transitions_in_window": total,
            "transitions_matched": hits,
            "transition_recall": (hits / total) if total else float("nan"),
            "median_event_gap_bars": (
                float(np.median(np.diff(np.sort(positions)))) if len(positions) > 1 else float("nan")
            ),
            "median_detection_delay_bars": (
                float(np.nanmedian(causal_events["detection_delay_bars"].to_numpy(dtype=float)))
                if mode == "causal" and len(causal_events) else float("nan")
            ),
            "runtime_ms": float(offline.runtime_ms if mode == "offline" else causal_result.runtime_ms),
            "trading_metrics": TRADING_NOTE,
            "caveat": CAVEAT,
        })

    comparison = pd.DataFrame()
    if feature in INPUT_NAMES:
        engine = ChangeDetectionEngine(EngineParams(input_name=feature))
        online = engine.run(inputs=prepared)["online"]
        flags_c = online["cusum_detected"].to_numpy(dtype=bool)
        flags_b = online["bocpd_detected"].to_numpy(dtype=bool)
        # Rebase to the analyzed slice (PELT positions are relative to `analyzed`).
        cusum_events = pd.DataFrame({"bar_index": np.flatnonzero(flags_c) - warmup})
        bocpd_events = pd.DataFrame({"bar_index": np.flatnonzero(flags_b) - warmup})
        cusum_events = cusum_events[cusum_events["bar_index"] >= 0]
        bocpd_events = bocpd_events[bocpd_events["bar_index"] >= 0]
        payload = compare_with_cusum_bocpd(
            pd.DataFrame({"bar_index": offline_pos}),
            cusum_events, bocpd_events,
            window_bars=int(matching_window_bars), span_bars=int(len(analyzed)),
        )
        comparison = payload["per_detector"].assign(
            n_pelt_classifications=len(payload["classifications"]),
            n_unmatched_cusum=len(payload["unmatched_cusum"]),
            n_unmatched_bocpd=len(payload["unmatched_bocpd"]),
        )
        comparison.attrs["classifications"] = payload["classifications"]
    else:
        LOGGER.warning(
            "feature %r is not a CUSUM/BOCPD input; skipping the cross-detector comparison",
            feature,
        )
    return pd.DataFrame(rows), offline_bp, causal_events, comparison


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_pelt_benchmark.py",
        description=__doc__.split("Examples")[0].strip(),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None)
    p.add_argument("--out", default="outputs/change_detection/pelt")
    p.add_argument("--input", default=None,
                   help="real-data input feature (default: change_detection.pelt.features[0])")
    p.add_argument("--cost-model", default=None, help="l2 | l1 | rbf (default: from config)")
    p.add_argument("--min-size", type=int, default=None)
    p.add_argument("--causal-window", type=int, default=None)
    p.add_argument("--causal-eval-freq", type=int, default=None)
    p.add_argument("--matching-window", type=int, default=None)
    p.add_argument("--oos-bars", type=int, default=None,
                   help="out-of-sample candles at the tail (default: change_detection.oos.min_oos_bars)")
    p.add_argument("--real-bars", type=int, default=None,
                   help="most recent candles used for the real-data section (default: 20000). "
                        "The causal walk is O(evaluations x window^2), so the full parquet is "
                        "not tractable and the recent window is what the comparison needs.")
    p.add_argument("--tolerance", type=int, default=4,
                   help="bars within which an event counts as matching an HMM transition")
    p.add_argument("--max-events-per-1000", type=float, default=10.0)
    p.add_argument("--max-false-alarm-rate", type=float, default=0.002,
                   help="synthetic stationary false alarms per bar above which a candidate is disqualified")
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--synthetic-bars", type=int, default=None)
    p.add_argument("--development-fraction", type=float, default=0.6)
    p.add_argument("--skip-synthetic", action="store_true")
    p.add_argument("--skip-real", action="store_true")
    p.add_argument("--fast", action="store_true", help="small battery, short development window")
    p.add_argument("--include-rbf", action="store_true",
                   help="also grid-search the rbf cost model (O(n^2), adds ~20 min)")
    p.add_argument("--quiet", action="store_true")
    return p


def _experiment_dir(out_dir: Path, payload: dict) -> Path:
    """A timestamped, content-hashed directory that is never overwritten."""
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:8]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return out_dir / f"pelt_{stamp}_{digest}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    change = cfg.get("change_detection") or {}
    pelt_cfg = dict(change.get("pelt") or {})
    oos_cfg = dict(change.get("oos") or {})

    feature = args.input or (pelt_cfg.get("features") or ["standardized_return"])[0]
    cost_model = args.cost_model or str(pelt_cfg.get("cost_model", "l2"))
    min_size = int(args.min_size if args.min_size is not None else pelt_cfg.get("min_size", 96))
    if cost_model not in available_cost_models():
        raise SystemExit(f"cost model {cost_model!r} unavailable; have {available_cost_models()}")
    causal_window = int(args.causal_window or pelt_cfg.get("window_length", 768))
    causal_eval_freq = int(args.causal_eval_freq or pelt_cfg.get("eval_frequency", 48))
    matching_window = int(args.matching_window or pelt_cfg.get("matching_window_bars", 8))
    oos_bars = int(args.oos_bars or oos_cfg.get("min_oos_bars", 1000))
    real_bars = int(args.real_bars if args.real_bars is not None else 20000)
    seeds = int(args.seeds if args.seeds is not None else (change.get("benchmark") or {}).get("seeds", 5))
    synthetic_bars = int(args.synthetic_bars if args.synthetic_bars is not None else
                         (change.get("benchmark") or {}).get("synthetic_bars", 2000))

    if args.fast:
        seeds = 1
        synthetic_bars = 800
        oos_bars = min(oos_bars, 1000)
        real_bars = min(real_bars, 5000)
        causal_window = min(causal_window, 384)

    cut = synthetic_bars // 2
    out_root = ROOT / args.out
    started = time.perf_counter()

    synthetic_summary = pd.DataFrame()
    selected: Dict[str, object] = {}
    locked: Dict[str, object] = {"cost_model": cost_model, "penalty": None, "min_size": min_size,
                                 "feature": feature, "source": "config"}

    # ---- 1. synthetic: select, then score held-out ------------------------------
    if not args.skip_synthetic:
        LOGGER.info("synthetic selection (%d seeds, %d bars, cut %d)", seeds, synthetic_bars, cut)
        params, dev_table = select_on_synthetic(
            seeds=seeds, n_bars=synthetic_bars, cut=cut,
            development_fraction=float(args.development_fraction), fast=args.fast,
            max_false_alarm_rate=float(args.max_false_alarm_rate),
            include_rbf=args.include_rbf,
        )
        selected = {
            "cost_model": params.cost_model, "penalty": float(params.penalty),
            "min_size": int(params.min_size), "feature": list(params.feature),
            "source": "synthetic development selection",
        }
        locked = dict(selected)
        held = score_synthetic_held_out(
            params, seeds=seeds, n_bars=synthetic_bars, cut=cut,
            development_fraction=float(args.development_fraction),
        )
        synthetic_summary = summarise_synthetic(held)
    else:
        dev_table = pd.DataFrame()
        held = pd.DataFrame()
        # Fall back to a fixed penalty from config when selection is skipped.
        locked["penalty"] = float(pelt_cfg.get("penalty", 20.0))
        selected = dict(locked)
        LOGGER.info("synthetic skipped; penalty locked from config: %s", locked["penalty"])

    # ---- 2. BTC/USDT: select on development, score OOS once ---------------------
    real_meta: Dict[str, object] = {"skipped": True}
    btc_selection = pd.DataFrame()
    oos_scores = pd.DataFrame()
    oos_breakpoints = pd.DataFrame()
    oos_causal_events = pd.DataFrame()
    comparison = pd.DataFrame()
    if not args.skip_real:
        data_path = ROOT / str(oos_cfg.get("data_path", "data/BTCUSDT_binance-futures_15m.parquet"))
        LOGGER.info("loading %s", data_path)
        ohlcv, _ = load_ohlcv(str(data_path), cfg)
        if len(ohlcv) > real_bars:
            LOGGER.info("restricting real-data section to the last %s candles", f"{real_bars:,}")
            ohlcv = ohlcv.iloc[-real_bars:]
        if len(ohlcv) <= oos_bars:
            raise SystemExit(f"{data_path.name} too short for {oos_bars:,} OOS bars.")
        vol_window = int(change.get("vol_window", 96))
        prepared = prepare_inputs(ohlcv, vol_window=vol_window, inputs=(feature,))
        inputs = prepared.frame
        warmup = int(prepared.warmup_bars)
        oos_origin = max(len(inputs) - oos_bars, warmup)
        dev_inputs = inputs.iloc[warmup:oos_origin]

        oos_labels_path = Path(str(oos_cfg.get(
            "hmm_predictions_path", "outputs/real_futures/holdout_predictions.csv")))
        dev_labels_path = Path(str(oos_cfg.get("hmm_development_predictions_path")
                                   or oos_labels_path.with_name("regime_predictions.csv")))
        dev_labels = _read_regime_labels(ROOT / dev_labels_path).reindex(dev_inputs.index)
        oos_labels = _read_regime_labels(ROOT / oos_labels_path)

        penalty, btc_selection = select_on_development(
            ohlcv, dev_labels, dev_inputs, cost_model=cost_model, min_size=min_size,
            volatility_features=(feature,), tolerance=int(args.tolerance),
            max_events_per_1000_bars=float(args.max_events_per_1000),
        )
        locked = {"cost_model": cost_model, "penalty": float(penalty), "min_size": min_size,
                  "feature": feature, "source": "btcusdt development selection"}

        oos_scores, oos_breakpoints, oos_causal_events, comparison = score_out_of_sample(
            ohlcv, oos_labels, prepared, warmup, oos_bars=oos_bars,
            cost_model=cost_model, penalty=penalty, min_size=min_size, feature=feature,
            tolerance=int(args.tolerance), matching_window_bars=matching_window,
            causal_window=causal_window, causal_eval_freq=causal_eval_freq,
        )
        real_meta = {
            "skipped": False, "data_path": str(data_path), "feature": feature,
            "real_bars_used": int(len(ohlcv)), "vol_window": vol_window,
            "oos_bars": int(len(inputs) - oos_origin),
            "warmup_bars": warmup, "oos_origin_bar": int(oos_origin),
            "oos_window": [str(inputs.index[oos_origin]) if len(inputs) else None,
                           str(inputs.index[-1]) if len(inputs) else None],
            "locked": locked, "causal_window": causal_window,
            "causal_eval_frequency": causal_eval_freq, "trading_metrics": TRADING_NOTE,
            "caveat": CAVEAT,
        }

    # ---- 3. persist -------------------------------------------------------------
    target = _experiment_dir(out_root, {"args": vars(args), "ts": time.time()})
    if target.exists():
        raise SystemExit(f"experiment directory already exists, refusing to overwrite: {target}")
    target.mkdir(parents=True, exist_ok=False)
    written: List[Path] = []

    def _save(name: str, frame: Optional[pd.DataFrame] = None, payload: Optional[dict] = None) -> None:
        path = target / name
        if frame is not None:
            frame.to_csv(path, index=False)
        else:
            path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        written.append(path)

    if not dev_table.empty:
        _save("synthetic_development_selection.csv", frame=dev_table)
    if not held.empty:
        _save("synthetic_held_out_scores.csv", frame=held)
    if not synthetic_summary.empty:
        _save("synthetic_summary.csv", frame=synthetic_summary)
    if not btc_selection.empty:
        _save("btcusdt_development_selection.csv", frame=btc_selection)
    if not oos_scores.empty:
        _save("btcusdt_oos_scores.csv", frame=oos_scores)
    if not oos_breakpoints.empty:
        _save("btcusdt_oos_breakpoints.csv", frame=oos_breakpoints)
    if not oos_causal_events.empty:
        _save("btcusdt_oos_causal_events.csv", frame=oos_causal_events)
    if not comparison.empty:
        _save("btcusdt_comparison_vs_cusum_bocpd.csv", frame=comparison)
        classes = comparison.attrs.get("classifications")
        if classes is not None and len(classes):
            _save("btcusdt_agreement_classifications.csv", frame=classes)

    _save("selected_parameters.json", payload={
        "selected_on": "development only",
        "selected": selected, "locked": locked,
        "trading_metrics": TRADING_NOTE, "caveat": CAVEAT,
    })
    _save("benchmark_metadata.json", payload={
        "synthetic": {"skipped": bool(args.skip_synthetic), "seeds": seeds,
                      "n_bars": synthetic_bars, "planted_change_bar": cut,
                      "development_fraction": float(args.development_fraction),
                      "scenarios": list(SCENARIOS), "match_tolerance_bars": MATCH_TOLERANCE_BARS},
        "btcusdt": real_meta,
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "trading_metrics": TRADING_NOTE, "caveat": CAVEAT,
    })

    if not args.quiet:
        print()
        print(f"[pelt-benchmark] {TRADING_NOTE}")
        print(f"[pelt-benchmark] {CAVEAT}")
        print(f"[pelt-benchmark] locked: {json.dumps(locked, default=str)}")
        try:
            shown = target.relative_to(ROOT)
        except ValueError:
            shown = target
        print(f"[pelt-benchmark] artifacts under {shown}:")
        for item in written:
            print(f"    {item.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
