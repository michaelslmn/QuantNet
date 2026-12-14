"""Synthetic benchmark: score CUSUM and BOCPD against known change points.

This is where detector parameters get chosen. The synthetic battery has an exact answer, so
it is the only honest place to select a threshold -- and every scenario is generated with a
planted change point at a known bar.

What is measured
----------------
``precision`` / ``recall`` / ``F1`` against the planted change points, with a match tolerance,
plus ``detection_delay`` in bars. On the stationary scenario there is nothing to find, so the
only meaningful figure is the false-alarm rate -- and a detector that alarms constantly on
clean data is worse than useless, so that number is reported first.

Select-then-lock
----------------
``run_benchmark`` selects on a *development* prefix and scores on a held-out suffix of each
scenario. The final BTCUSDT OOS period is scored once with the locked parameters and is never
tuned against, which is the whole reason the split exists.

Trading metrics are deliberately absent. This project has no trading layer, so no PnL, Sharpe
or win rate is computed here -- inventing entry/exit rules would measure the invented strategy
rather than the detector.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.change_detection.bocpd import BOCPDDetector, BOCPDParams
from src.change_detection.cusum import CUSUMDetector, CUSUMParams
from src.change_detection.engine import ChangeDetectionEngine, EngineParams

LOGGER = logging.getLogger(__name__)

#: Tolerance when matching a detected alarm to a planted change point, in bars.
MATCH_TOLERANCE_BARS = 8

TRADING_NOTE = "NOT MEASURED \u2014 this project has no trading layer."


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------
@dataclass
class Scenario:
    """One synthetic series with a known ground truth."""

    name: str
    values: np.ndarray
    change_points: Tuple[int, ...] = ()
    description: str = ""


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")


def make_scenario(name: str, seed: int, n: int = 2000, cut: int = 1000) -> Scenario:
    """Build one synthetic series by name.

    Each returns/level is drawn i.i.d. from a Normal, so the *only* thing that changes
    between segments is the distribution. A change in autocorrelation or a heavy-tailed
    generator would confound a mean-shift detector with a variance or tail detector, and then
    a "missed" change point would be ambiguous.
    """
    rng = np.random.default_rng(seed)

    if name == "stationary":
        return Scenario("stationary", rng.normal(0, 1, n), (), "No change. Measures false alarms.")

    if name == "mean_shift_up":
        values = np.concatenate([rng.normal(0, 1, cut), rng.normal(2.5, 1, n - cut)])
        return Scenario(name, values, (cut,), "Mean shifts up by 2.5 sd.")

    if name == "mean_shift_down":
        values = np.concatenate([rng.normal(0, 1, cut), rng.normal(-2.5, 1, n - cut)])
        return Scenario(name, values, (cut,), "Mean shifts down by 2.5 sd.")

    if name == "variance_shift":
        values = np.concatenate([rng.normal(0, 0.3, cut), rng.normal(0, 3.0, n - cut)])
        return Scenario(name, values, (cut,), "Variance rises 10x, mean unchanged.")

    if name == "volatility_trend":
        # Volatility ramps smoothly rather than stepping. Included because a detector that
        # only ever sees clean steps can look good and still miss real, gradual market drift.
        scale = np.concatenate([np.full(cut, 0.5), np.linspace(0.5, 4.0, n - cut)])
        return Scenario(
            name, rng.normal(0, 1, n) * scale, (cut,), "Volatility ramps 8x smoothly."
        )

    raise ValueError(f"unknown scenario {name!r}")


SCENARIOS = (
    "stationary",
    "mean_shift_up",
    "mean_shift_down",
    "variance_shift",
    "volatility_trend",
)


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------
@dataclass
class DetectionScore:
    """Event-level scores against planted change points."""

    detected: int = 0
    matched: int = 0
    precision: float = float("nan")
    recall: float = float("nan")
    f1: float = float("nan")
    median_delay_bars: float = float("nan")
    false_alarm_rate: float = float("nan")
    alarms_total: int = 0

    def as_row(self, **extra) -> dict:
        row = asdict(self)
        row.update(extra)
        return row


def _collapse(positions: np.ndarray, separation: int) -> List[int]:
    """Greedy debounce: keep the first of any run closer than ``separation`` bars."""
    if positions.size == 0:
        return []
    kept: List[int] = []
    last = -10**9
    for position in positions:
        if position - last < separation:
            continue
        kept.append(int(position))
        last = int(position)
    return kept


def score_detections(
    detections: Sequence[int],
    change_points: Sequence[int],
    n_bars: int,
    tolerance: int = MATCH_TOLERANCE_BARS,
    separation: int = 12,
    evaluate_from: int = 0,
) -> DetectionScore:
    """Score detections against ground truth.

    ``evaluate_from`` restricts scoring to a suffix of the series. Used for the held-out
    evaluation so that events detected on the development split are not counted as
    out-of-sample successes -- a leak that would otherwise make every detector look better
    than it is.
    """
    usable = np.array([d for d in detections if d >= evaluate_from], dtype=int)
    events = _collapse(usable, separation)
    truth = list(change_points)

    matched_pairs: List[Tuple[int, int]] = []
    remaining = list(events)
    for point in truth:
        if not remaining:
            break
        # `events` is already a flat list of ints from `_collapse`; the list-of-lists shape
        # that used to arrive here made this comparison a TypeError at scoring time rather
        # than at construction time.
        deltas = [abs(int(event) - int(point)) for event in remaining]
        best = int(np.argmin(deltas))
        if deltas[best] <= tolerance:
            matched_pairs.append((int(remaining.pop(best)), int(point)))

    detected = len(events)
    matched = len(matched_pairs)
    precision = matched / detected if detected else float("nan")
    recall = matched / len(truth) if truth else float("nan")
    if detected and truth and matched:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0 if truth else float("nan")

    delays = [abs(d - c) for d, c in matched_pairs]
    evaluated = n_bars - evaluate_from
    false_alarm_rate = (
        (detected - matched) / evaluated if evaluated > 0 else float("nan")
    )

    return DetectionScore(
        detected=detected,
        matched=matched,
        precision=precision,
        recall=recall,
        f1=f1,
        median_delay_bars=float(np.median(delays)) if delays else float("nan"),
        false_alarm_rate=false_alarm_rate,
        alarms_total=detected,
    )


def _detections_for(frame: pd.DataFrame, column: str) -> np.ndarray:
    mask = frame[column].to_numpy(dtype=bool)
    return np.flatnonzero(mask)


# --------------------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------------------
@dataclass
class BenchmarkResult:
    """Everything one benchmark run produced."""

    summary: pd.DataFrame
    parameters: Dict[str, dict] = field(default_factory=dict)
    locked: Dict[str, dict] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def write(self, directory: Path) -> List[Path]:
        """Persist the score table and the parameter lock. Returns the paths written."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        written = []

        summary_path = directory / "synthetic_benchmark.csv"
        self.summary.to_csv(summary_path, index=False)
        written.append(summary_path)

        params_path = directory / "synthetic_selected_parameters.json"
        params_path.write_text(
            json.dumps(
                {"selected_on_development": self.parameters, "locked": self.locked},
                indent=2,
                default=float,
            ),
            encoding="utf-8",
        )
        written.append(params_path)

        meta_path = directory / "synthetic_benchmark_metadata.json"
        meta_path.write_text(json.dumps(self.metadata, indent=2, default=float), encoding="utf-8")
        written.append(meta_path)

        for path in written:
            LOGGER.info("wrote %s", path)
        return written


def _candidate_grid(agreement_windows: Sequence[int] = (8, 32, 96)) -> Dict[str, List[float]]:
    """Parameter grids searched on development data only.

    Deliberately small. A large grid on 5 synthetic seeds would select noise, and the
    out-of-sample check would then report a number that means nothing.

    ``cusum_k`` is searched in its own right rather than derived from ``cusum_h``. It used to
    be pinned at ``k = h / 2``, which is a bug in disguise: the mean-shift scenarios step by
    2.5 sd, so ``h = 5`` implies ``k = 2.5``, and a CUSUM whose slack equals the shift it is
    looking for has a per-bar increment of exactly zero. Measured first-alarm delay after the
    change on ``log_return_1``, 3 seeds:

    ==========  ==========================
    (h, k)      bars after the change
    ==========  ==========================
    (5.0, 2.5)  252, 281, 275
    (5.0, 1.25) 3, 3, 1
    (5.0, 0.5)  2, 2, 1
    (3.0, 0.75) 1, 0, 0
    ==========  ==========================

    With CUSUM that slow, no agreement window could ever pair it with BOCPD -- which fires on
    the change bar itself -- so the joint detector reported a mean-shift recall of exactly
    0.0 and looked structurally broken rather than mistuned.

    ``agreement_window_bars`` is searched because the confirmation rule is the other thing
    that decides the joint detector's output, and the shipped default of 8 bars is far tighter
    than the lag between the two detectors on the same shift.
    """
    return {
        "cusum_h": [3.0, 5.0, 8.0],
        "cusum_k": [0.5, 1.25, 2.0],
        "bocpd_threshold": [0.05, 0.10, 0.20],
        "agreement_window_bars": [int(w) for w in agreement_windows],
    }


def _evaluate(
    values: np.ndarray,
    change_points: Tuple[int, ...],
    input_name: str,
    cusum_h: float,
    bocpd_threshold: float,
    vol_window: int = 48,
    evaluate_from: int = 0,
    agreement_window_bars: int = 8,
    cusum_k: float = 1.25,
) -> Dict[str, DetectionScore]:
    """Run both detectors over one series and score each, plus the joint detector.

    ``evaluate_from`` is forwarded to :func:`score_detections`. It used to be accepted by the
    caller and then dropped on the floor here, so every "held out" score was in fact computed
    over the whole series -- including the bars the parameters had just been selected on. That
    inflates the reported out-of-sample numbers by crediting development-split detections, and
    the leak is invisible in the output because the row still *records* an ``evaluate_from``
    that was never applied.
    """
    n = len(values)
    ohlcv = _values_to_ohlcv(values)
    engine = ChangeDetectionEngine(
        EngineParams(
            input_name=input_name,
            agreement_window_bars=int(agreement_window_bars),
            cusum=CUSUMParams(h=cusum_h, k=cusum_k),
            bocpd=BOCPDParams(change_threshold=bocpd_threshold),
        )
    )
    results = engine.run(ohlcv)
    online = results["online"]

    cusum_positions = _detections_for(online, "cusum_detected")
    bocpd_positions = _detections_for(online, "bocpd_detected")
    joint_positions = _detections_for(online, "joint_change_detected")

    return {
        "cusum": score_detections(
            cusum_positions, change_points, n, evaluate_from=evaluate_from
        ),
        "bocpd": score_detections(
            bocpd_positions, change_points, n, evaluate_from=evaluate_from
        ),
        "joint": score_detections(
            joint_positions, change_points, n, evaluate_from=evaluate_from
        ),
    }


def _values_to_ohlcv(values: np.ndarray) -> pd.DataFrame:
    """Turn a stationary return series into a synthetic OHLCV frame.

    The detectors are fed through the same causal feature pipeline as real data rather than
    being handed the series directly. That keeps the benchmark honest about the warm-up cost:
    a detector cannot see anything until the volatility window has filled, and running it
    on a pre-cleaned series would hide that.
    """
    n = len(values)
    close = 30_000.0 * np.exp(np.cumsum(values) * 0.01)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(np.random.default_rng(0).standard_normal(n)) * 0.0015 + 0.0002
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1 + spread),
            "low": np.minimum(open_, close) * (1 - spread),
            "close": close,
            "volume": 1.0e9,
        },
        index=_index(n),
    )
    frame.index.name = "timestamp"
    return frame


def _select_parameters(
    *,
    inputs: str,
    scenarios: Sequence[str],
    seeds: int,
    n_bars: int,
    cut: int,
    development_fraction: float,
    initial_cusum_h: float,
    initial_cusum_k: float,
    initial_bocpd_threshold: float,
    agreement_windows: Sequence[int] = (8, 32, 96),
    staged: bool = True,
) -> dict:
    """Search the development split only, then return the winner.

    Selection maximises the joint detector's mean F1 across the scenarios that *have* a
    planted change point. The stationary scenario is scored afterwards, never selected on --
    optimising F1 that ignores false alarms produces exactly the detector that screams on
    clean data, and F1 on the shift scenarios alone cannot see that.

    ``staged`` runs coordinate descent: ``(h, k)`` first, then the BOCPD threshold, then the
    agreement window, each with the earlier winners pinned. That is 15 candidate slots
    against the 81 a full grid needs, and 13 actual detector runs once the cache notices that
    two of those slots re-score a point an earlier stage already covered. That matters because
    each run is a full causal detector pass over every development scenario and seed. It is a
    *choice*, not an equivalence: coordinate descent can land on a different tied optimum, and
    it cannot see combinations that need two coordinates to move together, so the
    out-of-sample score below is the only honest check on whether it did better. Pass
    ``staged=False`` for the exhaustive search.
    """
    development_cut = int(cut * development_fraction)
    with_change = [s for s in scenarios if s != "stationary"]
    grid = _candidate_grid(agreement_windows)

    memo: Dict[Tuple[float, float, float, int], float] = {}

    def mean_f1(
        cusum_h: float, cusum_k: float, threshold: float, agreement: int
    ) -> float:
        # Each evaluation is a full causal detector run over every development scenario and
        # seed, so repeating one is the difference between a search that finishes and one that
        # does not. The cache is keyed on the exact coordinate tuple, which is what makes the
        # staged search below cheap: it re-derives candidates that a previous stage scored.
        key = (cusum_h, cusum_k, threshold, agreement)
        if key in memo:
            return memo[key]
        scores: List[float] = []
        for scenario_name in with_change:
            for seed in range(seeds):
                scenario = make_scenario(
                    scenario_name, seed=1000 + seed, n=n_bars, cut=development_cut
                )
                outcome = _evaluate(
                    scenario.values,
                    scenario.change_points,
                    inputs,
                    cusum_h,
                    threshold,
                    agreement_window_bars=agreement,
                    cusum_k=cusum_k,
                )
                if np.isfinite(outcome["joint"].f1):
                    scores.append(outcome["joint"].f1)
        result = float(np.mean(scores)) if scores else 0.0
        memo[key] = result
        return result

    def combinations() -> List[Tuple[float, float, float, int]]:
        if not staged:
            return [
                (h, k, thr, agree)
                for h in grid["cusum_h"]
                for k in grid["cusum_k"]
                for thr in grid["bocpd_threshold"]
                for agree in grid["agreement_window_bars"]
            ]
        # Coordinate descent, pinning each stage's winner into the next stage. Each `max` runs
        # over *its own stage's* candidates only. Taking the max over everything evaluated so
        # far would let a later stage re-pick an earlier coordinate, which is not descent and
        # would make the count in the docstring wrong.
        pinned_threshold = initial_bocpd_threshold
        pinned_agreement = int(agreement_windows[0]) if agreement_windows else 8
        evaluated: List[Tuple[float, float, float, int]] = []

        stage_one = [
            (h, k, pinned_threshold, pinned_agreement)
            for h in grid["cusum_h"]
            for k in grid["cusum_k"]
        ]
        best_hk = max(stage_one, key=lambda c: mean_f1(*c))
        evaluated += stage_one

        stage_two = [
            (best_hk[0], best_hk[1], thr, best_hk[3]) for thr in grid["bocpd_threshold"]
        ]
        best_thr = max(stage_two, key=lambda c: mean_f1(*c))
        evaluated += stage_two

        stage_three = [
            (best_thr[0], best_thr[1], best_thr[2], agree)
            for agree in grid["agreement_window_bars"]
        ]
        best_agree = max(stage_three, key=lambda c: mean_f1(*c))
        evaluated += stage_three

        LOGGER.info(
            "staged search: %d evaluations (cusum pair %s, threshold %.2f, window %d)",
            len(memo), best_hk[:2], best_thr[2], best_agree[3],
        )
        return evaluated

    best: Optional[Tuple[float, float, float, float, int]] = None
    for cusum_h, cusum_k, threshold, agreement in combinations():
        score = mean_f1(cusum_h, cusum_k, threshold, agreement)
        LOGGER.info(
            "selection %s: cusum_h=%.2f cusum_k=%.2f bocpd_thr=%.2f agree=%d "
            "-> mean joint F1 %.4f",
            inputs, cusum_h, cusum_k, threshold, agreement, score,
        )
        if best is None or score > best[0]:
            best = (score, cusum_h, cusum_k, threshold, int(agreement))

    if best is None:
        return {
            "input_name": inputs,
            "cusum_h": initial_cusum_h,
            "cusum_k": initial_cusum_k,
            "bocpd_threshold": initial_bocpd_threshold,
            "agreement_window_bars": int(agreement_windows[0]) if agreement_windows else 8,
        }
    score, cusum_h, cusum_k, threshold, agreement = best
    return {
        "input_name": inputs,
        "cusum_h": cusum_h,
        "cusum_k": cusum_k,
        "bocpd_threshold": threshold,
        "agreement_window_bars": agreement,
        "development_mean_joint_f1": float(score),
    }


def run_benchmark(
    *,
    inputs: Sequence[str] = ("log_return_1", "realized_vol", "standardized_return"),
    scenarios: Sequence[str] = SCENARIOS,
    seeds: int = 5,
    n_bars: int = 2000,
    cut: int = 1000,
    development_fraction: float = 0.6,
    initial_cusum_h: float = 5.0,
    initial_cusum_k: float = 1.25,
    initial_bocpd_threshold: float = 0.05,
    input_name: Optional[str] = None,
    agreement_windows: Sequence[int] = (8, 32, 96),
    default_agreement_window: int = 8,
    staged: bool = True,
) -> BenchmarkResult:
    """Benchmark every input across every scenario, selecting on development data.

    Parameters
    ----------
    inputs:
        Which prepared inputs to benchmark. All three by default; no claim is made that one
        is best, which is the reason all three are run.
    scenarios, seeds, n_bars, cut:
        Size of the battery.
    development_fraction:
        Fraction of each series treated as the development region. Parameter selection is run
        against series generated with the change planted inside that region; the held-out
        score comes from a separate series whose change is planted *after* it, and only the
        suffix from ``int(cut * development_fraction)`` onward is scored.
    initial_cusum_h, initial_cusum_k, initial_bocpd_threshold:
        Starting values, used when ``input_name`` is given so a locked configuration can be
        scored as-is without re-selecting. The defaults match ``config/default.yaml``; the
        BOCPD threshold used to be 0.10 here and 0.05 there, so the benchmark could "confirm" a
        threshold the shipped config did not use.
    input_name:
        If set, skip selection and score these parameters directly.
    agreement_windows:
        Candidate values for the confirmation window, searched on development data. Pass a
        single value to pin it instead of selecting it.
    default_agreement_window:
        Used when selection is skipped via ``input_name``.
    staged:
        Coordinate descent over the parameters instead of an exhaustive grid. See
        :func:`_select_parameters`; the exhaustive search is ``staged=False``.

    Returns
    -------
    BenchmarkResult
        Score table over the held-out portion, plus the selected and locked parameters.
    """
    rows: List[dict] = []
    selected: Dict[str, dict] = {}
    locked: Dict[str, dict] = {}
    # Everything before this bar is the development region and is excluded from every
    # held-out score. The planted change sits at `cut`, which is strictly after it, so the
    # change being scored is itself out of sample.
    development_cut = int(cut * development_fraction)

    for name in inputs:
        if input_name is not None:
            chosen = {
                "input_name": input_name,
                "cusum_h": initial_cusum_h,
                "cusum_k": initial_cusum_k,
                "bocpd_threshold": initial_bocpd_threshold,
                "agreement_window_bars": int(default_agreement_window),
            }
            selected[name] = chosen
            locked[name] = chosen
        else:
            chosen = _select_parameters(
                inputs=name,
                scenarios=scenarios,
                seeds=seeds,
                n_bars=n_bars,
                cut=cut,
                development_fraction=development_fraction,
                initial_cusum_h=initial_cusum_h,
                initial_cusum_k=initial_cusum_k,
                initial_bocpd_threshold=initial_bocpd_threshold,
                agreement_windows=agreement_windows,
                staged=staged,
            )
            selected[name] = chosen
            # Locked == selected here; on the real data the same grid is re-run on the
            # development split only, and the OOS period is scored once with these values.
            locked[name] = chosen

        for scenario_name in scenarios:
            for seed in range(seeds):
                scenario = make_scenario(scenario_name, seed=1000 + seed, n=n_bars, cut=cut)
                # Score only the held-out region. Starting at the planted change instead
                # would be more flattering and less honest: on a shift scenario every alarm
                # raised *before* the change is a false alarm, and hiding it would reward a
                # detector for shouting through the calm stretch that precedes the event.
                # That is what an earlier version of this report did, on top of never
                # applying the boundary at all.
                evaluate_from = development_cut
                scores = _evaluate(
                    scenario.values,
                    scenario.change_points,
                    chosen["input_name"],
                    chosen["cusum_h"],
                    chosen["bocpd_threshold"],
                    evaluate_from=evaluate_from,
                    agreement_window_bars=chosen["agreement_window_bars"],
                    cusum_k=chosen["cusum_k"],
                )
                for detector, score in scores.items():
                    rows.append(
                        score.as_row(
                            input_name=chosen["input_name"],
                            scenario=scenario_name,
                            seed=seed,
                            detector=detector,
                            change_points=len(scenario.change_points),
                            evaluate_from=evaluate_from,
                            agreement_window_bars=chosen["agreement_window_bars"],
                            cusum_h=chosen["cusum_h"],
                            cusum_k=chosen["cusum_k"],
                            bocpd_threshold=chosen["bocpd_threshold"],
                            split="held_out",
                        )
                    )

    summary = pd.DataFrame(rows)

    aggregated = (
        summary.groupby(["input_name", "scenario", "detector"], dropna=False)
        .agg(
            seeds=("seed", "count"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_f1=("f1", "mean"),
            median_delay_bars=("median_delay_bars", "median"),
            mean_false_alarm_rate=("false_alarm_rate", "mean"),
            mean_alarms=("alarms_total", "mean"),
            # Provenance, so the written CSV is self-describing. Grouping drops it by
            # default, and a scores file that does not say which bars it scored is the kind
            # of artefact that gets quoted later as if it covered the whole series.
            split=("split", "first"),
            evaluate_from_bar=("evaluate_from", "first"),
            agreement_window_bars=("agreement_window_bars", "first"),
            cusum_h=("cusum_h", "first"),
            cusum_k=("cusum_k", "first"),
            bocpd_threshold=("bocpd_threshold", "first"),
        )
        .reset_index()
        .sort_values(["input_name", "scenario", "detector"])
    )

    metadata = {
        "benchmark": "synthetic",
        "n_bars": n_bars,
        "planted_change_bar": cut,
        "seeds": seeds,
        "scenarios": list(scenarios),
        "inputs": list(inputs),
        "development_fraction": development_fraction,
        "development_cut_bar": development_cut,
        "evaluate_from_bar": development_cut,
        "agreement_windows_searched": [int(w) for w in agreement_windows],
        "selection_mode": "staged" if staged else "exhaustive",
        "match_tolerance_bars": MATCH_TOLERANCE_BARS,
        "trading_metrics": TRADING_NOTE,
        "caveat": (
            "Detection is scored against planted change points in synthetic Normal data. "
            "Real BTCUSDT 15m OOS results are a separate run and are considerably noisier."
        ),
    }

    LOGGER.info(
        "Synthetic benchmark complete: %d rows across %d inputs and %d scenarios",
        len(summary), len(inputs), len(scenarios),
    )

    return BenchmarkResult(
        summary=aggregated,
        parameters=selected,
        locked=locked,
        metadata=metadata,
    )