"""PELT (Pruned Exact Linear Time) change-point detection, alongside CUSUM and BOCPD.

The two online detectors watch a series as it arrives. PELT is a *batch* method: given a
signal it returns the exact-optimal segmentation under a segmented cost plus a penalty for
every extra segment. It is deliberately offered as an additional detector, not as a
replacement, because it answers a different question: instead of "has the behaviour of this
series changed just before now?" it is "where should the recent history be cut into
homogeneous segments?"

Two modes, kept strictly apart
------------------------------
``mode="offline"``
    One PELT run over the whole selected interval. The result is a retrospective
    segmentation: every breakpoint is ``historical``, and a breakpoint near the start of the
    interval can depend on observations later in it. This mode must never be described as a
    set of real-time alerts.

``mode="causal"``
    A walk-forward loop over trailing windows. At each evaluation timestamp ``t`` only the
    bars ``<= t`` are used; all earlier evaluations are kept as-is and never rewritten when a
    later window produces a different segmentation. The estimated breakpoint time (where the
    structural change is judged to have occurred inside the window) is recorded separately
    from the detection time (when the window had enough bars to reveal it), and the
    difference is reported as the detection delay in bars.

Event policy
------------
Trailing-window PELT revises older breakpoints as new data arrives, so the module never
mixes a fresh segmentation into an old one. Per evaluation, the output is append-only. A
separate tracker decides whether the *most recent* breakpoint of an evaluation is a new
event or a continuation of the previous one: an estimate is ``provisional`` until it has
satisfied ``confirmation_min_evals`` consecutive evaluations within
``confirmation_tolerance_bars``, at which point it becomes ``confirmed``. Historical
evaluation records are never modified, and an event whose latest estimate has moved beyond
the tolerance is flagged rather than silently renamed.

Scaling
-------
PELT's penalty is in the units of the input, so the *scale* of the feature is part of the
configuration, exactly as ``h`` and ``k`` are for CUSUM. The module accepts features that
are already causal (``standardized_return``, ``log_return_1``) verbatim, and offers a
multivariate combination where each column is scaled by a causal warm-up-then-frozen
estimate so no single column dominates the segment cost. No centered windows, no scaling
fitted on bars after the evaluation timestamp, no backfill.

Determinism
-----------
PELT is exact and the RBF kernel's gamma uses the median heuristic, so identical input and
parameters give identical breakpoints. This is asserted directly in ``tests/test_pelt.py``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

#: The three cost models this detector supports. Validated against the installed ``ruptures``
#: in :func:`validate_cost_model` rather than assumed, so an environment without ``ruptures``
#: fails fast with a clear message.
COST_MODELS = ("l1", "l2", "rbf")

#: Presence check only: ``ruptures.Pelt`` takes a string model name at construction, and
#: every string is validated against the installed package before a segmented cost is run.
try:  # pragma: no cover - import guard kept out of the pure logic
    from ruptures import Pelt as _Pelt  # noqa: F401
    from ruptures.costs import CostL1 as _CostL1, CostL2 as _CostL2, CostRbf as _CostRbf
    _COST_CLASSES = {"l1": _CostL1, "l2": _CostL2, "rbf": _CostRbf}
    _HAS_RUPTURES = True
except Exception:  # pragma: no cover - only reachable when ruptures is not installed
    _HAS_RUPTURES = False
    _COST_CLASSES = {}


def available_cost_models() -> Sequence[str]:
    """Cost models supported by the installed ``ruptures``. Empty means it is missing."""
    if not _HAS_RUPTURES:
        return ()
    return tuple(m for m in COST_MODELS if _COST_CLASSES[m] is not None)


def _cost_available(name: str) -> bool:
    return _HAS_RUPTURES and name in _COST_CLASSES and _COST_CLASSES[name] is not None


#: Event status vocabulary, shared with the UI so offline/provisional/confirmed are the same
#: strings everywhere.
STATUS_HISTORICAL = "historical"
STATUS_PROVISIONAL = "provisional"
STATUS_CONFIRMED = "confirmed"

DEFAULT_MATCHING_WINDOW_BARS = 8
"""Default window (bars) for pairing a PELT breakpoint with a CUSUM or BOCPD event."""


# --------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PELTParams:
    """Every knob PELT exposes. None of these are fitted to the out-of-sample period.

    Attributes
    ----------
    cost_model:
        ``"l1"`` (robust absolute deviation), ``"l2"`` (squared error, good for mean
        shifts) or ``"rbf"`` (nonlinear distributional similarity, can see changes a
        mean-shift metric would miss). Validated against the installed ``ruptures``.
    penalty:
        The penalty per segment in :func:`ruptures.Pelt.predict`. Higher = fewer
        breakpoints; lower = more. **Units matter**: the penalty is compared against the
        segment costs of the chosen feature, so it is meaningful relative to that
        feature's scale, and the value actually used is recorded on every breakpoint.
    min_size:
        Smallest allowed segment, in bars. Guards against implausibly short segments.
    jump:
        Candidate breakpoint grid spacing. ``jump=1`` tests every index; larger values are
        an approximation to that unrestricted search (cheaper, coarser).
    window_length:
        Trailing window (bars) used by the causal mode. 96 bars = 24 h at 15 m.
    eval_frequency:
        Bars between causal evaluations; the caller avoided a fresh PELT at every bar.
    confirmation_tolerance_bars:
        How far the most recent breakpoint may move between evaluations and still count
        as the same event.
    confirmation_min_evals:
        Consecutive evaluations within tolerance required before a provisional event
        becomes confirmed.
    feature:
        Which column(s) of the signal matrix to run PELT on. Single name for univariate;
        a tuple for the multivariate combination.
    scale_prefix_window:
        Warm-up bars used to fit the causal column scales for a multivariate signal.
    matching_window_bars:
        Window for pairing PELT breakpoints with CUSUM/BOCPD events.
    seed:
        Recorded for reproducibility. PELT itself is deterministic; the seed exists so an
        experiment record can state whether anything random was involved.
    """

    cost_model: str = "l2"
    penalty: float = 20.0
    min_size: int = 96
    jump: int = 5
    window_length: int = 768
    eval_frequency: int = 48
    confirmation_tolerance_bars: int = 8
    confirmation_min_evals: int = 3
    feature: Any = "standardized_return"
    scale_prefix_window: int = 256
    matching_window_bars: int = DEFAULT_MATCHING_WINDOW_BARS
    seed: Optional[int] = 42

    def __post_init__(self) -> None:
        if not _cost_available(self.cost_model):
            raise ValueError(
                f"cost model {self.cost_model!r} is not available in the installed "
                f"ruptures; available: {available_cost_models() or 'none (ruptures missing)'}. "
                "PELT will not silently substitute another cost model."
            )
        if self.cost_model not in COST_MODELS:
            raise ValueError(f"cost model must be one of {COST_MODELS}, got {self.cost_model!r}")
        if not np.isfinite(self.penalty) or self.penalty < 0:
            raise ValueError(f"penalty must be a finite number >= 0, got {self.penalty!r}")
        if int(self.min_size) < 1:
            raise ValueError(f"min_size must be at least 1 bar, got {self.min_size}")
        if int(self.jump) < 1:
            raise ValueError(f"jump must be at least 1, got {self.jump}")
        if int(self.window_length) < 2:
            raise ValueError(f"window_length must be at least 2 bars, got {self.window_length}")
        if int(self.eval_frequency) < 1:
            raise ValueError(f"eval_frequency must be at least 1 bar, got {self.eval_frequency}")
        if int(self.confirmation_tolerance_bars) < 0:
            raise ValueError("confirmation_tolerance_bars must be >= 0")
        if int(self.confirmation_min_evals) < 1:
            raise ValueError("confirmation_min_evals must be at least 1")
        if int(self.scale_prefix_window) < 2:
            raise ValueError("scale_prefix_window must be at least 2 bars")
        if int(self.min_size) > int(self.window_length):
            raise ValueError(
                f"min_size ({self.min_size}) must not exceed window_length "
                f"({self.window_length}); the trailing window would be too short for "
                "two minimum-sized segments."
            )
        # Normalise the feature specification to a stable tuple.
        feats = self.feature
        if isinstance(feats, str):
            feats = (feats,)
        object.__setattr__(self, "feature", tuple(feats))
        if not self.feature:
            raise ValueError("feature must name at least one column")

    @property
    def feature_name(self) -> str:
        """Human-readable name of the configured feature set."""
        return "+".join(self.feature)


def validate_cost_model(name: str) -> str:
    """Return ``name`` when available; raise a clear error otherwise.

    This is deliberately a hard error rather than a fallback: silently substituting one cost
    model for another would change what the detector means without telling anyone.
    """
    if _cost_available(name):
        return name
    raise ValueError(
        f"cost model {name!r} is unavailable in the installed ruptures "
        f"(available: {list(available_cost_models()) or 'none - is ruptures installed?'})."
    )


# --------------------------------------------------------------------------------------
# Causal scaling for multivariate signals
# --------------------------------------------------------------------------------------
def causal_column_scales(
    frame: pd.DataFrame, prefix_window: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Warm-up-then-frozen per-column scale, for the multivariate feature combination.

    Returns ``(mean, sd)`` arrays over the columns, estimated from the first
    ``prefix_window`` rows and then held fixed, matching the CUSUM warm-up design: a
    trailing scale would drift toward a new regime and absorb the very change PELT is meant
    to find. Columns that are constant over the prefix get scale 1 so a column with zero
    variance does not explode or vanish.
    """
    prefix = frame.iloc[: int(prefix_window)]
    mean = prefix.mean(axis=0).to_numpy(dtype="float64")
    sd = prefix.std(axis=0, ddof=1).to_numpy(dtype="float64")
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return mean, sd


def scale_columns(frame: pd.DataFrame, prefix_window: int) -> pd.DataFrame:
    """Center-and-scale every column by the causal prefix estimate, in place of raw columns.

    Only used for the multivariate combination where columns live on different scales. The
    univariate inputs are already in the units their thresholds are configured for and pass
    through untouched.
    """
    mean, sd = causal_column_scales(frame, prefix_window)
    scaled = frame.to_numpy(dtype="float64")
    scaled = (scaled - mean) / sd
    return pd.DataFrame(scaled, index=frame.index, columns=frame.columns)


# --------------------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------------------
def validate_signal(
    signal: pd.DataFrame, params: PELTParams, *, need_at_least: Optional[int] = None
) -> None:
    """Structural checks shared by both modes. Raises, never silently fixes.
    """
    if signal is None or signal.empty:
        raise ValueError("PELT needs a non-empty signal")
    if not isinstance(signal, pd.DataFrame):
        raise ValueError("PELT signal must be a DataFrame with a DatetimeIndex")
    if not isinstance(signal.index, pd.DatetimeIndex):
        raise ValueError("PELT signal needs a DatetimeIndex")
    missing = [c for c in params.feature if c not in signal.columns]
    if missing:
        raise KeyError(
            f"PELT feature(s) {missing} not in signal; have {list(signal.columns)}"
        )
    mat = signal[list(params.feature)].to_numpy(dtype="float64")
    if not np.isfinite(mat).all():
        bad = int((~np.isfinite(mat)).sum())
        raise ValueError(
            f"PELT signal contains {bad} non-finite value(s) (NaN/Inf). The detector "
            "refuses to convert invalid observations into valid-looking breakpoints; "
            "pass a cleaned feature slice instead."
        )
    need = int(need_at_least or (2 * params.min_size + 1))
    if len(signal) < need:
        raise ValueError(
            f"PELT needs at least {need} bars (2 x min_size + 1) to form one two-segment "
            f"segmentation; got {len(signal)}. Shorten min_size or use more data."
        )


# --------------------------------------------------------------------------------------
# The borderline logic shared by both modes
# --------------------------------------------------------------------------------------
def _run_pelt(
    matrix: np.ndarray, params: PELTParams, *, progress: Optional[Callable] = None
) -> np.ndarray:
    """Run ruptures PELT on ``matrix`` and return the 1-based segment boundaries.

    ``matrix`` is 2-D ``(n_samples, n_features)``. The returned boundaries are in
    ``ruptures``' convention: ``bkps[i]`` is the *exclusive* end of segment ``i``, their last
    entry is ``n_samples``, and segment ``i`` covers ``[bkps[i-1], bkps[i])``.
    """
    try:
        # RBF's bandwidth uses ruptures' median heuristic, which is deterministic; ruptures
        # itself is exact, so the same signal and parameters always return the same cut.
        algo = _Pelt(model=params.cost_model, min_size=int(params.min_size), jump=int(params.jump))
        algo.fit(matrix)
        bkps = algo.predict(pen=float(params.penalty))
    except Exception as exc:
        raise ValueError(
            f"PELT failed with cost model {params.cost_model!r}, penalty "
            f"{params.penalty:g}, min_size {params.min_size}, jump {params.jump}: {exc}"
        ) from exc
    out = np.asarray([int(b) for b in bkps], dtype=int)
    if out.size == 0 or out[-1] != len(matrix):
        # ruptures always ends each segmentation at len(matrix); guard anyway so a
        # surprising version cannot silently produce malformed segments.
        out = np.concatenate([out[out < len(matrix)], [len(matrix)]])
    return out


def _segments_bounds(
    bkps: np.ndarray, signal_len: int, min_size: int
) -> List[Tuple[int, int]]:
    """Turn ruptures boundaries into ``(start, end)`` exclusive index pairs."""
    starts = np.concatenate([[0], bkps[:-1]])
    ends = np.clip(bkps, 0, signal_len)
    bounds = [(int(s), int(e)) for s, e in zip(starts, ends)]
    # PELT with min_size never emits a sub-min-size segment; the guard below catches a
    # regression in the ruptures interface rather than fixing user data.
    for (s, e) in bounds:
        if e - s < min_size:
            raise AssertionError(
                f"internal: segment [{s}, {e}) is shorter than min_size={min_size}"
            )
    return bounds


# --------------------------------------------------------------------------------------
# Output containers
# --------------------------------------------------------------------------------------
@dataclass
class PELTSegmentation:
    """Result of one offline (full-interval) PELT run."""

    breakpoints: pd.DataFrame
    segments: pd.DataFrame
    params: PELTParams
    runtime_ms: float
    n_evaluated_bars: int

    @property
    def n_breakpoints(self) -> int:
        return len(self.breakpoints)


@dataclass
class PELTCausalResult:
    """Result of the walk-forward causal run.

    ``evaluations`` is the append-only per-bar record of what every window actually said,
    including every breakpoint it found and the detection delay of its most recent one.
    ``events`` is the deduplicated event tracker: one row per distinct latest-breakpoint
    estimate, with its provisional/confirmed status and when it was first seen, confirmed,
    and last seen. ``segments`` is the most recent window's segmentation (the live view).
    """

    evaluations: pd.DataFrame
    events: pd.DataFrame
    segments: pd.DataFrame
    params: PELTParams
    runtime_ms: float
    n_evaluations: int

    @property
    def n_events(self) -> int:
        return len(self.events)

    @property
    def n_evaluated_bars(self) -> int:
        """Bars the walk-forward actually evaluated (the length of the analysed series)."""
        if len(self.evaluations):
            return int(self.evaluations["window_end_index"].max()) + 1
        return 0


# --------------------------------------------------------------------------------------
# Event tracker (causal mode)
# --------------------------------------------------------------------------------------
def _track_events(
    evaluations: pd.DataFrame,
    params: PELTParams,
    *,
    hmm_regime: Optional[pd.Series] = None,
    cusum_events: Optional[pd.DataFrame] = None,
    bocpd_events: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Turn each evaluation's most recent breakpoint into a confirmed/provisional event list.

    A new estimate becomes a new event; an estimate within ``confirmation_tolerance_bars``
    of the previous event's latest estimate continues that event and increments its streak.
    ``confirmed_min_evals`` consecutive reaffirmations promote it to ``confirmed``. Historical
    evaluations are never rewritten; only this live view is updated.

    ``hmm_regime`` is a Series on the signal index; ``cusum_events``/``bocpd_events`` are
    debounced event frames (``bar_index`` + ``timestamp`` columns) used to record, for each
    final estimate, how close the nearest CUSUM/BOCPD event is (NaN when none within the
    matching window).
    """
    tolerance = int(params.confirmation_tolerance_bars)
    rows: List[Dict[str, Any]] = []
    window_bars = int(params.matching_window_bars)

    for _, ev in evaluations.iterrows():
        candidate = ev["live_candidate_index"]
        if pd.isna(candidate):
            # Evaluations without a live candidate are kept in history but cannot seed an
            # alert; the tracker simply sees nothing to confirm.
            continue
        bp = int(candidate)
        if not rows:
            rows.append(
                _event_row(
                    ev, bp, None, params,
                    hmm_regime=hmm_regime, cusum_events=cusum_events,
                    bocpd_events=bocpd_events, window_bars=window_bars,
                )
            )
            continue
        current = rows[-1]
        moved = abs(bp - int(current["latest_estimated_index"])) > tolerance
        if not moved:
            current["streak"] += 1
            current["latest_estimated_index"] = bp
            current["latest_estimated_timestamp"] = ev["live_candidate_timestamp"]
            # bar_index/timestamp stay in step so the events frame always points at the
            # latest estimate rather than silently becoming stale after reaffirmations.
            current["bar_index"] = bp
            current["timestamp"] = ev["live_candidate_timestamp"]
            if int(current["streak"]) >= int(params.confirmation_min_evals):
                if current["status"] != STATUS_CONFIRMED:
                    current["confirmed_at_eval_index"] = int(ev["eval_index"])
                current["status"] = STATUS_CONFIRMED
            current["last_seen_eval_index"] = int(ev["eval_index"])
            current["last_seen_eval_timestamp"] = ev["eval_timestamp"]
            current["detection_timestamp"] = ev["eval_timestamp"]
            current["detection_delay_bars"] = int(ev["detection_delay_bars"])
            current["hmm_regime"] = _regime_at(hmm_regime, ev["live_candidate_timestamp"])
            current["cusum_match_bars"] = _nearest_match_bars(
                current["latest_estimated_index"], cusum_events, window_bars
            )
            current["bocpd_match_bars"] = _nearest_match_bars(
                current["latest_estimated_index"], bocpd_events, window_bars
            )
        else:
            # The previous event's estimate moved beyond tolerance: that is a new event, not
            # a renamed one. The old row keeps its history untouched and is flagged as having
            # moved so nobody mistakes it for a stable signal.
            rows[-1]["moved_beyond_tolerance"] = True
            rows.append(
                _event_row(
                    ev, bp, None, params,
                    hmm_regime=hmm_regime, cusum_events=cusum_events,
                    bocpd_events=bocpd_events, window_bars=window_bars,
                )
            )

    out = pd.DataFrame(rows)
    if out.empty:
        out = pd.DataFrame(columns=_EVENT_COLUMNS)
    else:
        out = out.reindex(columns=[c for c in _EVENT_COLUMNS if c in out.columns])
    return out


_EVENT_COLUMNS = [
    "event_id",
    "bar_index",
    "timestamp",
    "first_seen_eval_index",
    "first_seen_eval_timestamp",
    "first_estimated_index",
    "first_estimated_timestamp",
    "latest_estimated_index",
    "latest_estimated_timestamp",
    "detection_timestamp",
    "detection_delay_bars",
    "status",
    "streak",
    "confirmed_at_eval_index",
    "last_seen_eval_index",
    "last_seen_eval_timestamp",
    "moved_beyond_tolerance",
    "hmm_regime",
    "cusum_match_bars",
    "bocpd_match_bars",
    "cost_model",
    "penalty",
    "min_size",
    "jump",
    "window_length",
    "feature",
]


def _event_row(
    ev: pd.Series,
    bp: int,
    confirmed_at,
    params: PELTParams,
    *,
    hmm_regime: Optional[pd.Series],
    cusum_events: Optional[pd.DataFrame],
    bocpd_events: Optional[pd.DataFrame],
    window_bars: int,
) -> Dict[str, Any]:
    return {
        "event_id": None,  # filled after the frame is assembled
        # bar_index/timestamp are the *latest* estimate shown on charts, matching the
        # ``bar_index`` convention that analysis.extract_events uses for CUSUM/BOCPD so the
        # comparison tables can share one vocabulary.
        "bar_index": bp,
        "timestamp": ev["live_candidate_timestamp"],
        "first_seen_eval_index": int(ev["eval_index"]),
        "first_seen_eval_timestamp": ev["eval_timestamp"],
        "first_estimated_index": bp,
        "first_estimated_timestamp": ev["live_candidate_timestamp"],
        "latest_estimated_index": bp,
        "latest_estimated_timestamp": ev["live_candidate_timestamp"],
        "detection_timestamp": ev["eval_timestamp"],
        "detection_delay_bars": int(ev["detection_delay_bars"]),
        "status": STATUS_PROVISIONAL,
        "streak": 1,
        "confirmed_at_eval_index": confirmed_at,
        "last_seen_eval_index": int(ev["eval_index"]),
        "last_seen_eval_timestamp": ev["eval_timestamp"],
        "moved_beyond_tolerance": False,
        "hmm_regime": _regime_at(hmm_regime, ev["live_candidate_timestamp"]),
        "cusum_match_bars": _nearest_match_bars(bp, cusum_events, window_bars),
        "bocpd_match_bars": _nearest_match_bars(bp, bocpd_events, window_bars),
        "cost_model": params.cost_model,
        "penalty": float(params.penalty),
        "min_size": int(params.min_size),
        "jump": int(params.jump),
        "window_length": int(params.window_length),
        "feature": params.feature_name,
    }


def _regime_at(hmm_regime: Optional[pd.Series], timestamp) -> Optional[str]:
    if hmm_regime is None or pd.isna(timestamp):
        return None
    value = hmm_regime.get(timestamp)
    return str(value) if pd.notna(value) else None


def _nearest_match_bars(
    bp_index: int, events: Optional[pd.DataFrame], window_bars: int
) -> Optional[float]:
    """Bar distance from ``bp_index`` to the nearest event in ``events``, else None.

    ``events`` carries a ``bar_index`` column (position within the full signal). Returns
    None when there is no event, or when every event lies beyond ``window_bars`` of the
    breakpoint: a far-away alarm must not be presented as agreeing with a PELT breakpoint.
    """
    if events is None or len(events) == 0:
        return None
    positions = np.asarray(events["bar_index"].to_numpy(dtype=float), dtype=float)
    deltas = np.abs(positions - float(bp_index))
    best = float(deltas.min())
    if not np.isfinite(best) or best > window_bars:
        return None
    return best


# --------------------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------------------
class PELTDetector:
    """PELT change-point detector behind a small, matrix-in/matrix-out interface.

    The class is stateless between calls: every method runs a fresh PELT from scratch, so
    the result depends only on the signal and the parameters. Both modes require a
    2-D DataFrame so the multivariate combination is a first-class input rather than a
    special case.
    """

    def __init__(self, params: Optional[PELTParams] = None) -> None:
        self.params = params or PELTParams()

    # -- offline ---------------------------------------------------------------
    def offline(
        self,
        signal: pd.DataFrame,
        *,
        hmm_regime: Optional[pd.Series] = None,
        cusum_events: Optional[pd.DataFrame] = None,
        bocpd_events: Optional[pd.DataFrame] = None,
        progress: Optional[Callable] = None,
    ) -> PELTSegmentation:
        """Segment the whole interval at once.

        Retrospective by construction: state clearly to the caller that breakpoints near the
        start of the window can depend on bars later in it. Returns every breakpoint tagged
        ``historical``, never ``provisional``/``confirmed``.
        """
        params = self.params
        validate_signal(signal, params)
        matrix = _feature_matrix(signal, params)
        t0 = _now_ms()
        bkps = _run_pelt(matrix, params, progress=progress)
        runtime_ms = _now_ms() - t0

        bounds = _segments_bounds(bkps, len(signal), int(params.min_size))
        segments = _segment_frame(signal, matrix, bounds, list(params.feature))
        breakpoints = _breakpoint_frame(
            signal, bounds, params, mode="offline", status=STATUS_HISTORICAL,
            hmm_regime=hmm_regime, cusum_events=cusum_events, bocpd_events=bocpd_events,
            detection_delay=None,
        )
        return PELTSegmentation(
            breakpoints=breakpoints,
            segments=segments,
            params=params,
            runtime_ms=runtime_ms,
            n_evaluated_bars=len(signal),
        )

    # -- causal ----------------------------------------------------------------
    def causal(
        self,
        signal: pd.DataFrame,
        *,
        hmm_regime: Optional[pd.Series] = None,
        cusum_events: Optional[pd.DataFrame] = None,
        bocpd_events: Optional[pd.DataFrame] = None,
        progress: Optional[Callable] = None,
    ) -> PELTCausalResult:
        """Walk forward over trailing windows, recording every evaluation verbatim.

        At each evaluation timestamp ``t`` the trailing window holds bars
        ``[t - window_length + 1, t]`` (or all available bars when the series is shorter).
        PELT runs on that window; the **last** breakpoint strictly inside the window is the
        live candidate. Absolute indices are recovered by adding the window's offset, so the
        map from relative to absolute bars is exact. Evaluations are append-only; later
        windows never rewrite earlier records.
        """
        params = self.params
        validate_signal(signal, params)
        index = signal.index
        n = len(signal)
        frequency = int(params.eval_frequency)
        window = int(params.window_length)

        rows: List[Dict[str, Any]] = []
        eval_positions = list(range(min(window, n) - 1, n, frequency))
        total = len(eval_positions)
        completed = 0
        for t in eval_positions:
            start = max(0, int(t) - window + 1)
            window_slice = signal.iloc[start : int(t) + 1]
            matrix = _feature_matrix(window_slice, params)
            t0 = _now_ms()
            bkps = _run_pelt(matrix, params, progress=progress)
            runtime_ms = _now_ms() - t0
            # ruptures boundaries are indices *within the slice*: bkps[i] is the exclusive
            # end of segment i, so it is also the 0-based index of segment i+1's first bar.
            # Absolute indices are the window's offset plus that position. The final
            # boundary (== slice length) is the end of the last segment, not a breakpoint.
            window_len = len(window_slice)
            abs_bkps = [start + int(b) for b in bkps if int(b) >= 1 and int(b) < window_len]
            # The most recent breakpoint strictly inside the window is the live candidate:
            # the one a real-time monitor could act on at this evaluation timestamp.
            live_candidate = max(abs_bkps) if abs_bkps else None

            row: Dict[str, Any] = {
                "eval_index": int(t),
                "eval_timestamp": index[int(t)],
                "window_start_index": int(start),
                "window_start_timestamp": index[int(start)],
                "window_end_index": int(t),
                "n_evaluated_bars": int(len(window_slice)),
                "breakpoints": list(abs_bkps),
                "breakpoint_timestamps": [index[b] for b in abs_bkps],
                "live_candidate_index": live_candidate,
                "live_candidate_timestamp": index[live_candidate] if live_candidate is not None else pd.NaT,
                "detection_delay_bars": (
                    int(t) - live_candidate if live_candidate is not None else None
                ),
                "runtime_ms": runtime_ms,
            }
            rows.append(row)
            completed += 1
            if progress is not None and (completed % max(1, total // 20) == 0 or completed == total):
                progress(int(completed), total, int(t), index[int(t)])

        evaluations = pd.DataFrame(rows)
        events = _track_events(
            evaluations, params, hmm_regime=hmm_regime,
            cusum_events=cusum_events, bocpd_events=bocpd_events,
        )
        if len(events):
            events["event_id"] = [f"pelt-e{i}" for i in range(len(events))]

        # Live view: the most recent evaluation's own segmentation, so a user sees the same
        # thing the tracker was last looking at.
        if len(evaluations):
            last = evaluations.iloc[-1]
            start = int(last["window_start_index"])
            end = int(last["window_end_index"]) + 1
            matrix = _feature_matrix(signal.iloc[start:end], params)
            bounds = _segments_bounds(_run_pelt(matrix, params), end - start, int(params.min_size))
            segments = _segment_frame(
                signal.iloc[start:end], matrix, bounds, list(params.feature)
            )
        else:
            segments = pd.DataFrame()

        return PELTCausalResult(
            evaluations=evaluations,
            events=events,
            segments=segments,
            params=params,
            runtime_ms=float(np.sum(evaluations["runtime_ms"].to_numpy(dtype=float))),
            n_evaluations=len(evaluations),
        )


# --------------------------------------------------------------------------------------
# Feature matrix preparation
# --------------------------------------------------------------------------------------
def _feature_matrix(signal: pd.DataFrame, params: PELTParams) -> np.ndarray:
    """The 2-D array PELT runs on, causal and scale-consistent.

    Single features pass through in their configured units. The multivariate combination is
    center-and-scaled by a warm-up-then-frozen prefix estimate so the segment cost is not
    dominated by whichever column happens to have the largest absolute values.
    """
    columns = list(params.feature)
    if len(columns) == 1:
        return signal[columns].to_numpy(dtype="float64").reshape(-1, 1)
    # The prefix shrinks toward the available history for short signals, but never below
    # two minimum-sized segments: scaling from a handful of bars would be noise.
    prefix = min(int(params.scale_prefix_window), len(signal))
    if prefix < 2 * int(params.min_size):
        raise ValueError(
            f"multivariate PELT needs at least 2 x min_size ({2 * int(params.min_size)}) bars "
            f"to fit the causal column scales; got {len(signal)}"
        )
    sub = signal[columns]
    return scale_columns(sub, prefix).to_numpy(dtype="float64")


# --------------------------------------------------------------------------------------
# Frame builders
# --------------------------------------------------------------------------------------
def _segment_frame(
    signal: pd.DataFrame, matrix: np.ndarray, bounds, feature_columns: List[str]
) -> pd.DataFrame:
    """Per-segment statistics, one row per segment of a segmentation."""
    rows = []
    for sid, (s, e) in enumerate(bounds):
        seg_matrix = matrix[s:e]
        rows.append(
            {
                "segment_id": sid,
                "start_index": int(s),
                "end_index": int(e - 1),  # inclusive last bar (exclusive end is `e`)
                "start_timestamp": signal.index[s],
                "end_timestamp": signal.index[e - 1],
                "length_bars": int(e - s),
                "mean": _stat(seg_matrix, "mean"),
                "std": _stat(seg_matrix, "std"),
                "min": _stat(seg_matrix, "min"),
                "max": _stat(seg_matrix, "max"),
            }
        )
    return pd.DataFrame(rows)


def _stat(segment: np.ndarray, kind: str) -> Any:
    """Numeric value (univariate) or per-column list of values (multivariate)."""
    if segment.shape[1] == 1:
        values = segment[:, 0]
    else:
        values = segment
    if kind == "mean":
        result = values.mean(axis=0)
    elif kind == "std":
        result = values.std(axis=0, ddof=0 if len(values) == 1 else 1)
    elif kind == "min":
        result = values.min(axis=0)
    else:
        result = values.max(axis=0)
    if segment.shape[1] == 1:
        return float(result)
    return [float(v) for v in np.atleast_1d(result)]


_BREAKPOINT_COLUMNS = (
    "bar_index", "timestamp",
    "prev_segment_start_index", "prev_segment_end_index",
    "prev_segment_start", "prev_segment_end",
    "new_segment_start_index", "new_segment_end_index",
    "new_segment_start", "new_segment_end",
    "prev_segment_length_bars", "new_segment_length_bars",
    "feature", "cost_model", "penalty", "min_size", "jump",
    "mode", "event_status", "hmm_regime",
    "cusum_match_bars", "bocpd_match_bars",
    "detection_timestamp", "detection_delay_bars",
)


def _breakpoint_frame(
    signal: pd.DataFrame,
    bounds,
    params: PELTParams,
    *,
    mode: str,
    status: str,
    hmm_regime: Optional[pd.Series],
    cusum_events: Optional[pd.DataFrame],
    bocpd_events: Optional[pd.DataFrame],
    detection_delay: Optional[int],
) -> pd.DataFrame:
    """One row per internal boundary of a segmentation (the breakpoints).

    ``bounds`` is the full ``(start, end)`` list; the first segment's start is not a
    breakpoint. For each internal boundary at bar ``b`` the previous segment is whatever
    preceded it and the new segment starts at ``b``, so both sides of the break are explicit.
    """
    rows: List[Dict[str, Any]] = []
    for i in range(1, len(bounds)):
        prev_s, prev_e = bounds[i - 1]
        new_s, new_e = bounds[i]
        bp = new_s
        rows.append(
            {
                "bar_index": int(bp),
                "timestamp": signal.index[bp],
                "prev_segment_start_index": int(prev_s),
                "prev_segment_end_index": int(prev_e - 1),
                "prev_segment_start": signal.index[prev_s],
                "prev_segment_end": signal.index[prev_e - 1],
                "new_segment_start_index": int(new_s),
                "new_segment_end_index": int(new_e - 1),
                "new_segment_start": signal.index[new_s],
                "new_segment_end": signal.index[new_e - 1],
                "prev_segment_length_bars": int(prev_e - prev_s),
                "new_segment_length_bars": int(new_e - new_s),
                "feature": params.feature_name,
                "cost_model": params.cost_model,
                "penalty": float(params.penalty),
                "min_size": int(params.min_size),
                "jump": int(params.jump),
                "mode": mode,
                "event_status": status,
                # Retrospective mode has no detection event: the breakpoint is *found* after
                # the fact, so there is deliberately no detection time to report.
                "hmm_regime": _regime_at(hmm_regime, signal.index[bp]),
                "cusum_match_bars": _nearest_match_bars(
                    bp, cusum_events, int(params.matching_window_bars)
                ),
                "bocpd_match_bars": _nearest_match_bars(
                    bp, bocpd_events, int(params.matching_window_bars)
                ),
                "detection_timestamp": None if status == STATUS_HISTORICAL else signal.index[bp],
                "detection_delay_bars": detection_delay,
            }
        )
    # An empty segmentation must still present the full schema: the UI and the comparison
    # helper read columns off this frame and would otherwise KeyError on a quiet window.
    return pd.DataFrame(rows, columns=list(_BREAKPOINT_COLUMNS))


# --------------------------------------------------------------------------------------
# One-to-one event matching (PELT vs CUSUM / PELT vs BOCPD)
# --------------------------------------------------------------------------------------
def match_one_to_one(
    pelt_events: pd.DataFrame,
    other_events: pd.DataFrame,
    *,
    window_bars: int = DEFAULT_MATCHING_WINDOW_BARS,
) -> pd.DataFrame:
    """Pair each PELT breakpoint with at most one neighbouring CUSUM/BOCPD event.

    Nearest-neighbour with reservation: each PELT breakpoint and each detector event may be
    used once, so a cluster of alarms cannot inflate the match count. Returned columns:
    ``bar_index`` (PELT), ``match_bar_index`` (nearest event, NaN when none), and
    ``match_distance_bars``.
    """
    if window_bars < 0:
        raise ValueError(f"window_bars must be >= 0, got {window_bars}")
    if len(pelt_events) == 0:
        return pd.DataFrame(columns=["bar_index", "match_bar_index", "match_distance_bars"])
    pelt_pos = np.asarray(pelt_events["bar_index"].to_numpy(dtype=int), dtype=int)
    other_pos = (
        np.asarray(other_events["bar_index"].to_numpy(dtype=int), dtype=int)
        if len(other_events)
        else np.array([], dtype=int)
    )
    used = set()
    rows = []
    for i, pos in enumerate(pelt_pos):
        if other_pos.size == 0:
            rows.append({"bar_index": int(pos), "match_bar_index": np.nan, "match_distance_bars": np.nan})
            continue
        deltas = np.abs(other_pos - int(pos))
        order = np.argsort(deltas, kind="stable")
        best = None
        for j in order:
            if int(deltas[j]) > window_bars:
                break
            if int(j) in used:
                continue
            best = int(j)
            break
        if best is None:
            rows.append({"bar_index": int(pos), "match_bar_index": np.nan, "match_distance_bars": np.nan})
        else:
            used.add(best)
            rows.append(
                {"bar_index": int(pos), "match_bar_index": int(other_pos[best]),
                 "match_distance_bars": float(deltas[best])}
            )
    return pd.DataFrame(rows)


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


# --------------------------------------------------------------------------------------
# Three-detector comparison (PELT vs CUSUM vs BOCPD)
# --------------------------------------------------------------------------------------
def compare_with_cusum_bocpd(
    pelt_events: pd.DataFrame,
    cusum_events: Optional[pd.DataFrame],
    bocpd_events: Optional[pd.DataFrame],
    *,
    window_bars: int = DEFAULT_MATCHING_WINDOW_BARS,
    span_bars: int = 0,
) -> Dict[str, Any]:
    """Report how PELT breakpoints line up with CUSUM and BOCPD events, honestly.

    Matching is nearest-neighbour and *one-to-one* for every pair (CUSUM->PELT,
    BOCPD->PELT), each on its own because the two online detectors fire at different rates.
    Matching happens separately for the two pairs, so "all three agree" means the PELT
    breakpoint is within ``window_bars`` of *a* CUSUM event and *a* BOCPD event -- the two
    can still be different alarms, and that is reported per event rather than smoothed over.

    Agreement here is **not accuracy**: it says the detectors are not contradicting each
    other on this tape. Precision/recall against labelled change times is only available on
    the synthetic battery, never inferred from how often two detectors agree.

    ``span_bars`` is the length of the analysed series in bars, used for the per-1,000-bar
    rates (all three detectors must be measured against the same denominator).

    Returns
    -------
    ``{"classifications", "per_detector", "unmatched_cusum", "unmatched_bocpd"}`` where
    ``classifications`` has one row per PELT event with an ``agreement`` class in
    ``all_three | pelt_cusum | pelt_bocpd | pelt_only``, ``per_detector`` is the
    comparison-table frame the UI renders, and ``unmatched_*`` are the CUSUM/BOCPD events
    that found no PELT breakpoint (their distances report the nearest PELT breakpoint).
    """
    empty = pd.DataFrame(columns=["bar_index"])
    c_events = cusum_events if cusum_events is not None else empty
    b_events = bocpd_events if bocpd_events is not None else empty

    pelt_c = match_one_to_one(pelt_events, c_events, window_bars=window_bars)
    pelt_b = match_one_to_one(pelt_events, b_events, window_bars=window_bars)
    match_c = pelt_c["match_bar_index"].notna().to_numpy(dtype=bool)
    match_b = pelt_b["match_bar_index"].notna().to_numpy(dtype=bool)

    classes = []
    for mc, mb in zip(match_c, match_b):
        if mc and mb:
            classes.append("all_three")
        elif mc:
            classes.append("pelt_cusum")
        elif mb:
            classes.append("pelt_bocpd")
        else:
            classes.append("pelt_only")

    classifications = pd.DataFrame(
        {
            "bar_index": pelt_events["bar_index"].to_numpy(dtype=int),
            "cusum_match_bars": pelt_c["match_distance_bars"].to_numpy(dtype=float),
            "bocpd_match_bars": pelt_b["match_distance_bars"].to_numpy(dtype=float),
            "agreement": classes,
        }
    )
    if "timestamp" in pelt_events.columns:
        classifications["timestamp"] = pelt_events["timestamp"].to_numpy()

    span = int(span_bars) if span_bars else max(int(len(pelt_events)), 1)

    def _rate(n_events: int) -> float:
        return float(1000.0 * n_events / span) if span else 0.0

    reversed_c = match_one_to_one(c_events, pelt_events, window_bars=window_bars)
    reversed_b = match_one_to_one(b_events, pelt_events, window_bars=window_bars)
    matched_c = int(reversed_c["match_bar_index"].notna().sum())
    matched_b = int(reversed_b["match_bar_index"].notna().sum())

    per_detector = pd.DataFrame(
        [
            {
                "detector": "PELT",
                "mode": "offline" if "event_status" in pelt_events.columns
                and (pelt_events["event_status"] == "historical").all() else "causal",
                "n_events": int(len(pelt_events)),
                "n_matched": int(match_c.sum() | match_b.sum()),
                "n_unmatched": int((~match_c & ~match_b).sum()),
                "rate_per_1000_bars": _rate(len(pelt_events)),
                "detection_delay_median_bars": _median_detection_delay(pelt_events),
                "stability": _stability(pelt_events),
            },
            {
                "detector": "CUSUM",
                "mode": "causal",
                "n_events": int(len(c_events)),
                "n_matched": matched_c,
                "n_unmatched": int(len(c_events) - matched_c),
                "rate_per_1000_bars": _rate(len(c_events)),
                "detection_delay_median_bars": np.nan,
                "stability": np.nan,
            },
            {
                "detector": "BOCPD",
                "mode": "causal",
                "n_events": int(len(b_events)),
                "n_matched": matched_b,
                "n_unmatched": int(len(b_events) - matched_b),
                "rate_per_1000_bars": _rate(len(b_events)),
                "detection_delay_median_bars": np.nan,
                "stability": np.nan,
            },
        ]
    )

    return {
        "classifications": classifications,
        "per_detector": per_detector,
        "unmatched_cusum": reversed_c[reversed_c["match_bar_index"].isna()],
        "unmatched_bocpd": reversed_b[reversed_b["match_bar_index"].isna()],
    }


def _median_detection_delay(events: pd.DataFrame) -> Optional[float]:
    col = "detection_delay_bars"
    if events is None or len(events) == 0 or col not in events.columns:
        return None
    values = events[col].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(np.median(values))


def _stability(events: pd.DataFrame) -> Optional[float]:
    """Share of events whose estimate never moved beyond the confirmation tolerance.

    For offline/historical events there is no tracker, so stability is ``NaN`` (there was
    nothing to be unstable).
    """
    if events is None or len(events) == 0:
        return None
    if "moved_beyond_tolerance" not in events.columns or events["moved_beyond_tolerance"].isna().all():
        return None
    moved = events["moved_beyond_tolerance"].fillna(False).to_numpy(dtype=bool)
    return float(1.0 - moved.mean())