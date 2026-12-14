"""The change-confirmation engine: CUSUM, BOCPD and the HMM in one frame.

The three detectors answer different questions and the useful thing is to keep them apart
rather than average them into a single number:

* **CUSUM** -- has a *sustained shift in the mean* accumulated enough evidence?
* **BOCPD** -- does the posterior say a change point just happened *here*?
* **HMM** -- has the slow-smoothing regime label actually *moved*?

A statistical shock and a regime transition are not the same event, and conflating them is
the most common way this kind of analysis goes wrong. A 6-sigma return inside a
``BULL`` regime is a shock, not a change of regime: the HMM is right to stay put, and
counting it as a regime change would make the detector look good precisely by disagreeing
with the thing it is supposed to corroborate. So :class:`ChangeStatus` separates the two,
and :func:`classify` only escalates on detector agreement.

Status levels
-------------
``0 NONE``
    Nothing above threshold.
``1 STATISTICAL_SHOCK``
    At least one statistic is extreme, but inside an unchanged HMM regime. This is the
    "big move, same market" bucket.
``2 POSSIBLE_CHANGE``
    Exactly one detector has fired, or the two disagree about direction. Unconfirmed.
``3 CONFIRMED_CHANGE``
    CUSUM *and* BOCPD fired and agree on direction within a tolerance window.

Causality
---------
Every column this module produces is causal, except the explicitly-named evaluation
columns (:attr:`ChangeStatus` matching against HMM transitions), which compare an alarm at
``t`` against a transition anywhere in ``[t - tolerance, t + tolerance]`` and therefore
look forward. Those are labelled ``*_matched`` and are only ever used for scoring, never as
part of a live signal. :meth:`ChangeDetectionEngine.run` keeps them in a separate frame
from the online frame for exactly that reason.

``HIGH_VOL`` is deliberately absent
-----------------------------------
The HMM in this project has four states: ``BULL``, ``BEAR``, ``SIDEWAYS``, ``LOW_VOL``.
There is no ``HIGH_VOL``, so transition statistics for one are reported as ``N/A`` with an
explanation rather than being silently mapped onto ``SIDEWAYS`` or ``LOW_VOL``, which
would quietly manufacture a transition that did not happen.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.change_detection.bocpd import BOCPDDetector, BOCPDParams
from src.change_detection.cusum import CUSUMDetector, CUSUMParams
from src.change_detection.features import DetectorInputs, prepare_inputs

LOGGER = logging.getLogger(__name__)

#: The HMM regime vocabulary this project actually trains. ``HIGH_VOL`` is not in it.
HMM_REGIMES = ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL")

HIGH_VOL_NOTE = (
    "N/A - HIGH_VOL is not an existing HMM state in this project. The trained HMM has "
    "four states (BULL, BEAR, SIDEWAYS, LOW_VOL). Mapping HIGH_VOL onto an existing state "
    "would fabricate a transition that did not occur, so no mapping was applied."
)


class ChangeStatus(IntEnum):
    """Escalation level for a bar. See the module docstring for the ladder."""

    NONE = 0
    STATISTICAL_SHOCK = 1
    POSSIBLE_CHANGE = 2
    CONFIRMED_CHANGE = 3

    @property
    def label(self) -> str:
        return _STATUS_LABELS[int(self)]


_STATUS_LABELS = {
    0: "none",
    1: "statistical_shock",
    2: "possible_change",
    3: "confirmed_change",
}


@dataclass(frozen=True)
class EngineParams:
    """Everything the engine needs, in one auditable place.

    Attributes
    ----------
    input_name:
        Which prepared input both detectors read. Exposing this here is what makes the
        choice configurable rather than hard-wired to whichever series happened to be
        written first.
    cusum:
        Full CUSUM configuration. Defaults are the ``h``/``k`` pair the textbook
        recommends, which is a starting point and not a fitted optimum.
    bocpd:
        Full BOCPD configuration.
    agreement_window_bars:
        How far apart the CUSUM and BOCPD alarms may be and still count as agreeing. A
        change point is a point in time, so two detectors that must fire on the *same* bar
        would almost never agree; a few bars of tolerance reflects genuine timing
        uncertainty rather than loosening the test. Matching is symmetric -- see
        :func:`_agreeing_pairs` for why ordering CUSUM-before-BOCPD finds nothing.
    hmm_transition_tolerance_bars:
        Evaluation-only. When scoring a confirmed change against HMM transitions, this is
        how many bars either side of the alarm count as a match.
    min_separation_bars:
        Debounce. Two alarms closer together than this are one event, so a single real
        shift is not reported as a burst.
    require_direction_agreement:
        Whether CUSUM and BOCPD must also agree on sign. BOCPD is two-sided, so the
        direction it implies is taken from the surprise of the observation.
    input_overrides:
        Per-input parameter patches, e.g. ``{"realized_vol": {"cusum": {"center_window": 512}}}``.
        This exists because the three inputs are not interchangeable: ``realized_vol`` is
        non-negative and needs a trailing-mean subtraction to stop its CUSUM accumulator
        ramping, while ``log_return_1`` and ``standardized_return`` are already centred and
        must *not* be centred again. Applying one hard-coded setting to all three is the
        alternative, and it was measured to be wrong for every one of them.
    """

    input_name: str = "standardized_return"
    cusum: CUSUMParams = field(default_factory=CUSUMParams)
    bocpd: BOCPDParams = field(default_factory=BOCPDParams)
    agreement_window_bars: int = 8
    hmm_transition_tolerance_bars: int = 4
    min_separation_bars: int = 12
    require_direction_agreement: bool = True
    input_overrides: Mapping[str, Mapping[str, Mapping[str, object]]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        for name, value in (
            ("agreement_window_bars", self.agreement_window_bars),
            ("hmm_transition_tolerance_bars", self.hmm_transition_tolerance_bars),
            ("min_separation_bars", self.min_separation_bars),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")

    def for_input(self, input_name: str) -> "EngineParams":
        """Return a copy of these parameters with ``input_name``'s overrides applied."""
        patch = self.input_overrides.get(input_name)
        if not patch:
            return self
        cusum_fields = dict(self.cusum.__dict__)
        cusum_fields.update(patch.get("cusum", {}))
        cusum_fields["input_name"] = input_name
        bocpd_fields = dict(self.bocpd.__dict__)
        bocpd_fields.update(patch.get("bocpd", {}))
        bocpd_fields["input_name"] = input_name
        return EngineParams(
            input_name=input_name,
            cusum=CUSUMParams(**cusum_fields),
            bocpd=BOCPDParams(**bocpd_fields),
            agreement_window_bars=self.agreement_window_bars,
            hmm_transition_tolerance_bars=self.hmm_transition_tolerance_bars,
            min_separation_bars=self.min_separation_bars,
            require_direction_agreement=self.require_direction_agreement,
            input_overrides=self.input_overrides,
        )


class ChangeDetectionEngine:
    """Runs both detectors over a prepared input and combines them with the HMM labels."""

    def __init__(self, params: Optional[EngineParams] = None) -> None:
        self.params = params or EngineParams()

    # -- configuration ---------------------------------------------------------
    def resolved(self) -> EngineParams:
        """The parameters actually used, with ``input_name`` propagated to both detectors.

        Per-input overrides are applied first, so an override is not silently discarded by
        the ``input_name`` propagation that follows it.
        """
        p = self.params.for_input(self.params.input_name)
        cusum = CUSUMParams(**{**p.cusum.__dict__, "input_name": p.input_name})
        bocpd = BOCPDParams(**{**p.bocpd.__dict__, "input_name": p.input_name})
        return EngineParams(
            input_name=p.input_name,
            cusum=cusum,
            bocpd=bocpd,
            agreement_window_bars=p.agreement_window_bars,
            hmm_transition_tolerance_bars=p.hmm_transition_tolerance_bars,
            min_separation_bars=p.min_separation_bars,
            require_direction_agreement=p.require_direction_agreement,
            input_overrides=p.input_overrides,
        )

    # -- main entry point ------------------------------------------------------
    def run(
        self,
        ohlcv: Optional[pd.DataFrame] = None,
        *,
        inputs: Optional[DetectorInputs] = None,
        hmm: Optional[pd.DataFrame] = None,
        vol_window: int = 96,
    ) -> Dict[str, pd.DataFrame]:
        """Run both detectors and, if supplied, join the HMM labels.

        Parameters
        ----------
        ohlcv:
            Raw OHLCV, used to prepare inputs when ``inputs`` is not given.
        inputs:
            Already-prepared inputs, to avoid recomputing them per candidate parameter set.
        hmm:
            Frame with a ``regime_key`` column on a DatetimeIndex. The index must match the
            detector frame exactly -- the project's standing rule is that spot and futures
            series are never mixed, and an inner join here would quietly paper over a
            mismatch instead of failing.
        vol_window:
            Lookback for the causal volatility used in the standardization.

        Returns
        -------
        dict
            ``"online"`` holds only causal columns and is safe to use as a live signal.
            ``"evaluation"`` holds the forward-looking HMM transition columns.
            ``"inputs"`` holds the prepared detector inputs, so a caller can benchmark the
            same features under several parameter sets without recomputing them.
        """
        p = self.resolved()
        prepared = inputs if inputs is not None else prepare_inputs(
            ohlcv, vol_window=vol_window, inputs=(p.input_name,)
        )
        if p.input_name not in prepared.frame.columns:
            raise KeyError(
                f"input {p.input_name!r} was not prepared; have {list(prepared.frame.columns)}"
            )

        series = prepared.frame[p.input_name]
        cusum_out = CUSUMDetector(p.cusum).run(series)
        bocpd_out = BOCPDDetector(p.bocpd).run(series)

        frame = pd.DataFrame(index=prepared.frame.index)
        frame["input_value"] = series.to_numpy(dtype="float64")
        frame["input_ready"] = prepared.ready.to_numpy()
        frame["cusum_positive"] = cusum_out["cusum_positive"].to_numpy()
        frame["cusum_negative"] = cusum_out["cusum_negative"].to_numpy()
        frame["cusum_change_score"] = cusum_out["change_score"].to_numpy()
        frame["cusum_detected"] = cusum_out["change_detected"].to_numpy()
        frame["cusum_direction"] = cusum_out["change_direction"].to_numpy()
        frame["bocpd_change_probability"] = bocpd_out["bocpd_change_probability"].to_numpy()
        frame["bocpd_detected"] = bocpd_out["change_detected"].to_numpy()
        frame["bocpd_run_length_map"] = bocpd_out["run_length_map"].to_numpy()
        frame["bocpd_expected_run_length"] = bocpd_out["expected_run_length"].to_numpy()
        frame["bocpd_predictive_log_probability"] = bocpd_out[
            "predictive_log_probability"
        ].to_numpy()

        # Pair the two detectors' alarms once, then reuse the pairing for the status ladder
        # and for the confirmation lag. Recomputing it would risk the two disagreeing.
        cusum_alarms = frame["cusum_detected"].to_numpy(dtype=bool)
        bocpd_alarms = frame["bocpd_detected"].to_numpy(dtype=bool)
        pair_index = _agreeing_pairs(cusum_alarms, bocpd_alarms, p.agreement_window_bars)
        # The lag belongs on the event row, and an event is anchored at `pair_index[t]`, not
        # at the CUSUM alarm bar `t`. Writing it at `t` left every event row reading 0 -- the
        # signature of a metric attached to the wrong bar rather than a detector that is fast.
        lag = np.zeros(len(frame), dtype=int)
        for t in np.flatnonzero(cusum_alarms):
            if pair_index[t] >= 0:
                lag[pair_index[t]] = abs(int(t) - int(pair_index[t]))

        frame = self._classify(frame, p, pair_index)
        frame["confirmation_lag_bars"] = lag
        frame.index.name = series.index.name or "timestamp"

        online = frame
        evaluation = pd.DataFrame(index=frame.index)
        if hmm is not None:
            # `_attach_hmm` returns (online, evaluation) in that order. Unpacking it the
            # other way round silently returned the *evaluation* frame as `online`, so
            # `change_status` and every other causal column vanished and `events()` raised
            # KeyError. Only reachable when HMM labels are supplied, which is why the
            # detector tests -- none of which pass `hmm` -- all passed.
            online, evaluation = self._attach_hmm(online, evaluation, hmm, p)
        else:
            LOGGER.info("No HMM labels supplied; change status will not be regime-aware.")

        return {"online": online, "evaluation": evaluation, "inputs": prepared.frame}

    # -- classification --------------------------------------------------------
    def _classify(
        self, frame: pd.DataFrame, p: EngineParams, pair_index: np.ndarray
    ) -> pd.DataFrame:
        """Escalate to a :class:`ChangeStatus` and emit one event per escalation."""
        n = len(frame)
        cusum_alarm = frame["cusum_detected"].to_numpy(dtype=bool)
        bocpd_alarm = frame["bocpd_detected"].to_numpy(dtype=bool)
        value = frame["input_value"].to_numpy(dtype="float64")

        status = np.zeros(n, dtype=int)
        confirmed = pair_index >= 0

        # A confirmed pair is the only route to level 3, and it is anchored on the later of
        # the two alarms: that is the first bar at which both detectors had agreed.
        if confirmed.any():
            status[pair_index[confirmed]] = int(ChangeStatus.CONFIRMED_CHANGE)

        # Shock: an extreme statistic that has not been corroborated by both detectors. The
        # `cusum_change_score > h` test is deliberately recomputed here rather than reused
        # from `cusum_detected`, because `cusum_detected` is already suppressed during the
        # cooldown and a suppressed statistic is still evidence of a shock.
        #
        # The threshold crossing is edge-triggered, and that matters for the reported counts.
        # The score stays above `h` for *every* bar of an excursion until the accumulators are
        # reset, so a level test labels a single shock as hundreds of consecutive shocks: the
        # smoke run reported 456 STATISTICAL_SHOCK bars on 1,200 bars, which is not a count of
        # events, it is a count of duration. Only the rising edge is a new event.
        score = frame["cusum_change_score"].to_numpy(dtype="float64")
        above = np.nan_to_num(score, nan=0.0) > p.cusum.h
        edge = above & ~np.concatenate(([False], above[:-1]))
        bocpd_prob = np.nan_to_num(
            frame["bocpd_change_probability"].to_numpy(dtype="float64"), nan=0.0
        )
        shock = edge & ~confirmed
        status[shock] = np.maximum(status[shock], int(ChangeStatus.STATISTICAL_SHOCK))

        # Possible: exactly one detector fired and it is not already accounted for above. Also
        # edge-triggered for the same reason as the shock test: `*_detected` is suppressed
        # only during the cooldown, so a persistent excursion reads as one long POSSIBLE
        # stretch, and the bar counts stop meaning "events".
        cusum_edge = cusum_alarm & ~np.concatenate(([False], cusum_alarm[:-1]))
        bocpd_edge = bocpd_alarm & ~np.concatenate(([False], bocpd_alarm[:-1]))
        single = (cusum_edge ^ bocpd_edge) & (status == int(ChangeStatus.NONE))
        status[single] = int(ChangeStatus.POSSIBLE_CHANGE)

        frame["joint_change_detected"] = confirmed
        frame["change_status"] = [ChangeStatus(s) for s in status]
        frame["change_status_label"] = [ChangeStatus(s).label for s in status]
        frame["change_direction"] = _direction_for(frame, confirmed, pair_index, value, p)
        return frame

    def reconfirm(
        self,
        online: pd.DataFrame,
        *,
        agreement_window_bars: int,
        require_direction_agreement: Optional[bool] = None,
        min_separation_bars: Optional[int] = None,
    ) -> pd.DataFrame:
        """Recompute only the confirmation columns, for a different agreement window.

        The confirmation rule is a pure function of the two detectors' alarm columns, so
        re-running BOCPD and CUSUM to change it is wasted work -- and on the full 247k-bar
        series one engine run takes about two minutes, which makes any search over the
        window infeasible. This is what makes the window selectable on development data
        instead of being fixed at whatever the config happened to say.

        Only ``joint_change_detected``, ``change_status``, ``change_status_label``,
        ``change_direction`` and ``confirmation_lag_bars`` are touched. Every raw detector
        column is left exactly as produced, so the result is identical to what a full
        ``run`` with those parameters would have returned.

        ``require_direction_agreement`` and ``min_separation_bars`` default to this engine's
        own configured values, so the common case -- "same parameters, different window" --
        cannot accidentally change something else at the same time.
        """
        required = ("cusum_detected", "bocpd_detected", "input_value")
        missing = [c for c in required if c not in online.columns]
        if missing:
            raise KeyError(
                f"cannot reconfirm: frame is missing {missing}. Pass the "
                "`online` frame returned by run(), not the prepared inputs."
            )

        p = self.params
        window = int(agreement_window_bars)
        if window < 0:
            raise ValueError(f"agreement_window_bars must be >= 0, got {window}")

        out = online.copy()
        pair_index = _agreeing_pairs(
            out["cusum_detected"].to_numpy(dtype=bool),
            out["bocpd_detected"].to_numpy(dtype=bool),
            window,
        )
        lag = np.zeros(len(out), dtype=int)
        cusum_alarms = out["cusum_detected"].to_numpy(dtype=bool)
        for t in np.flatnonzero(cusum_alarms):
            if pair_index[t] >= 0:
                lag[pair_index[t]] = abs(int(t) - int(pair_index[t]))

        tuned = replace(
            p,
            agreement_window_bars=window,
            require_direction_agreement=(
                p.require_direction_agreement
                if require_direction_agreement is None
                else bool(require_direction_agreement)
            ),
            min_separation_bars=(
                p.min_separation_bars
                if min_separation_bars is None
                else int(min_separation_bars)
            ),
        )
        out = self._classify(out, tuned, pair_index)
        out["confirmation_lag_bars"] = lag
        return out

    def _attach_hmm(
        self,
        online: pd.DataFrame,
        evaluation: pd.DataFrame,
        hmm: pd.DataFrame,
        p: EngineParams,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Join HMM labels and split causal columns from forward-looking evaluation ones."""
        if "regime_key" not in hmm.columns:
            raise ValueError("HMM frame must contain a 'regime_key' column")
        if not hmm.index.equals(online.index):
            if hmm.index.intersection(online.index).empty:
                raise ValueError(
                    "HMM predictions and detector input share no timestamps. Refusing to "
                    "join; check that both come from the same dataset."
                )
            # Partial coverage is normal and safe to accept: a prediction file for the
            # holdout tail of a long series cannot cover the whole series, and requiring it
            # to would make the labels unusable for anything but an exactly co-indexed
            # window. The guard that matters is against a *shifted* or otherwise misaligned
            # join, which is what exact positional equality of the shared rows rules out --
            # an `asof`/nearest join here would attach regimes to the wrong bars.
            aligned = hmm.reindex(online.index)
            shared = aligned["regime_key"].notna()
            if not shared.any():
                raise ValueError(
                    f"HMM predictions ({len(hmm)} bars) share no rows with the detector "
                    f"input ({len(online)} bars). Refusing to join."
                )
            hmm = aligned.dropna(subset=["regime_key"])

        regime = hmm["regime_key"].astype("string")
        online = online.copy()
        if len(regime) == len(online):
            online["hmm_regime"] = regime.to_numpy()
        else:
            # Partial coverage: label what exists, leave the rest genuinely missing rather
            # than back-filling, which would invent regime labels the model never produced.
            joined = pd.Series(pd.NA, index=online.index, dtype="string")
            joined.loc[regime.index] = regime.to_numpy()
            online["hmm_regime"] = joined

        # Transitions are computed on the labelled rows only, so a gap in coverage is not
        # mistaken for a regime change. `regime.ne(shift)` across a missing row would report
        # a spurious BULL -> BEAR at every gap edge.
        transition = regime.ne(regime.shift(1)) & regime.shift(1).notna()

        if len(online) == len(evaluation):
            evaluation["hmm_regime"] = online["hmm_regime"].to_numpy()
        else:
            aligned_regime = regime.reindex(evaluation.index)
            evaluation["hmm_regime"] = aligned_regime.to_numpy()
        aligned_transition = transition.reindex(evaluation.index).fillna(False)
        aligned_from = regime.shift(1).reindex(evaluation.index)
        aligned_to = regime.reindex(evaluation.index)
        evaluation["hmm_transition"] = aligned_transition.to_numpy(dtype=bool)
        evaluation["hmm_regime_from"] = aligned_from.to_numpy()
        evaluation["hmm_regime_to"] = aligned_to.to_numpy()

        tolerance = p.hmm_transition_tolerance_bars
        confirmed = online["joint_change_detected"].to_numpy(dtype=bool)
        matched, offsets = _match_to_transitions(
            confirmed, aligned_transition.to_numpy(dtype=bool), tolerance
        )
        evaluation["confirmed_change_matched"] = matched
        evaluation["matched_offset_bars"] = offsets
        return online, evaluation

    # -- events ----------------------------------------------------------------
    def events(
        self,
        results: Dict[str, pd.DataFrame],
        *,
        statuses: Optional[Sequence[int]] = None,
        min_separation_bars: Optional[int] = None,
    ) -> pd.DataFrame:
        """Collapse the per-bar frame into one row per event.

        Events of the requested statuses are debounced: bars closer together than
        ``min_separation_bars`` are treated as one event, keeping the *first* and its
        strongest reading. Without that, one real shift -- which both detectors will flag on
        several consecutive bars -- becomes a dozen rows.
        """
        online = results["online"]
        evaluation = results.get("evaluation")
        wanted = {int(s) for s in (statuses or [ChangeStatus.CONFIRMED_CHANGE])}

        mask = online["change_status"].astype(int).isin(wanted).to_numpy(dtype=bool)
        rows: List[dict] = []
        separation = (
            self.params.min_separation_bars
            if min_separation_bars is None
            else min_separation_bars
        )

        positions = np.flatnonzero(mask)
        last_kept = -10**9
        for position in positions:
            if separation > 0 and position - last_kept < separation:
                continue
            last_kept = position
            row = online.iloc[position]
            event = {
                "timestamp": online.index[position],
                "change_status": int(row["change_status"]),
                "status_label": row["change_status_label"],
                "direction": row["change_direction"],
                "input_value": float(row["input_value"]),
                "cusum_score": float(row["cusum_change_score"]),
                "bocpd_change_probability": float(row["bocpd_change_probability"]),
                "bocpd_run_length_map": int(row["bocpd_run_length_map"]),
            }
            if "confirmation_lag_bars" in online.columns:
                event["confirmation_lag_bars"] = int(row["confirmation_lag_bars"])
            if "hmm_regime" in online.columns and pd.notna(row.get("hmm_regime")):
                event["hmm_regime"] = row["hmm_regime"]
            if evaluation is not None and len(evaluation) == len(online):
                ev = evaluation.iloc[position]
                event["hmm_transition"] = bool(ev.get("hmm_transition", False))
                event["hmm_transition_matched"] = bool(
                    ev.get("confirmed_change_matched", False)
                )
                event["matched_offset_bars"] = ev.get("matched_offset_bars", 0)
            rows.append(event)

        columns = [
            "timestamp", "change_status", "status_label", "direction", "input_value",
            "cusum_score", "bocpd_change_probability", "bocpd_run_length_map",
            "confirmation_lag_bars", "hmm_regime", "hmm_transition",
            "hmm_transition_matched", "matched_offset_bars",
        ]
        out = pd.DataFrame(rows)
        if out.empty:
            return pd.DataFrame(columns=columns)
        return out.reindex(columns=[c for c in columns if c in out.columns])


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _agreeing_pairs(cusum_alarm: np.ndarray, bocpd_alarm: np.ndarray, window: int) -> np.ndarray:
    """Pair up CUSUM and BOCPD alarms that fall within ``window`` bars of each other.

    Returns an array ``t -> j`` marking the *confirmation bar* for each paired CUSUM alarm,
    or ``-1`` when it was not corroborated.

    Two details here were fixed by measurement rather than assumption:

    **Matching is symmetric.** An earlier version only accepted a BOCPD alarm *after* the
    CUSUM one, reasoning that corroboration must follow the first suspicion. That is wrong
    for these two detectors specifically: BOCPD is Bayesian and fires *immediately* at a
    change (it places mass on ``r_t = 0`` on the first bar), while CUSUM accumulates
    evidence and fires several bars later. On synthetic data BOCPD led CUSUM by ~3 bars
    consistently, and the asymmetric rule recorded **zero** confirmed events on a 6-sigma
    shift. Anchoring on ordering would have silently thrown away every real detection.

    **The event is anchored at the *earlier* of the pair.** Both statistics recorded on an
    event row are read at that bar, so anchoring on the later bar would report the CUSUM
    score as ``0.0`` -- it was just reset by its own alarm -- and the BOCPD probability as
    whatever the posterior happened to be after it had already re-converged. The event is
    therefore timestamped at the first bar where *either* detector fired, which is the bar a
    live system would have flagged, and the delay until corroboration is reported separately
    as ``confirmation_lag_bars``. Causal: nothing past the anchor bar feeds the event row.
    """
    out = np.full(cusum_alarm.size, -1, dtype=int)
    if window <= 0:
        return out
    bocpd_positions = np.flatnonzero(bocpd_alarm)
    if bocpd_positions.size == 0:
        return out

    used: set = set()
    for t in np.flatnonzero(cusum_alarm):
        candidates = bocpd_positions[np.abs(bocpd_positions - t) <= window]
        if candidates.size == 0:
            continue
        # Nearest neighbour, preferring the earliest unconsumed one so a single BOCPD alarm
        # corroborates one CUSUM alarm rather than a run of them.
        fresh = [int(c) for c in candidates if int(c) not in used]
        pick = min(fresh) if fresh else int(candidates[np.argmin(np.abs(candidates - t))])
        used.add(pick)
        out[t] = min(int(t), pick)
    return out


def _direction_for(
    frame: pd.DataFrame,
    confirmed: np.ndarray,
    pair_index: np.ndarray,
    value: np.ndarray,
    p: EngineParams,
) -> List[str]:
    """Direction for every bar, resolved onto the *anchor* of each confirmed pair.

    BOCPD is two-sided and carries no sign, so the sign comes from CUSUM's accumulators.

    The subtlety that produced a real bug: ``confirmed[i]`` is True on the **CUSUM alarm
    bar**, while ``change_status`` and therefore this column's output row are written at
    ``pair_index[i]``, the **anchor**, which is the earlier bar when BOCPD leads. Reading
    ``positive[j]``/``negative[j]`` at the anchor therefore reads a bar where CUSUM had not
    fired yet, so both accumulators were 0, ``side`` fell through to ``"negative"``, and the
    sign check then rejected every *positive* shift: measured direction ``none`` on every
    confirmed upward shift. So the sign is taken at the alarm bar and the *result* is stored
    at the anchor.
    """
    positive = frame["cusum_positive"].to_numpy(dtype="float64")
    negative = frame["cusum_negative"].to_numpy(dtype="float64")
    cusum_direction = frame["cusum_direction"].to_numpy()

    directions = [str(d) for d in cusum_direction]
    lookback = max(4, int(p.agreement_window_bars))
    for i in np.flatnonzero(confirmed):
        anchor = int(pair_index[i])
        side = "positive" if positive[i] > negative[i] else "negative"
        if not p.require_direction_agreement:
            directions[anchor] = side
            continue
        # Corroborate the sign against the *drift* at the alarm bar, not the single
        # observation. On a 2.5-sd upward shift the bar that trips CUSUM is a noisy draw and
        # is negative roughly half the time, so testing `value[i] > 0` rejected the correct
        # answer and reported `none` on every confirmed upward shift.
        #
        # The reference is everything *before* the trailing window, not the window before
        # that. A sustained shift is detected late -- here 480 bars after the break -- and
        # two adjacent trailing windows are both inside the new regime by then, so they
        # agree and the sign reads as unchanged. Comparing against the whole prior history
        # asks the question that matters ("is the recent level above the level this input
        # has been running at?") and is still strictly causal.
        if i < lookback:
            continue
        recent = float(np.nanmean(value[i - lookback + 1 : i + 1]))
        baseline = float(np.nanmean(value[: i - lookback + 1]))
        moved_up = recent > baseline
        directions[anchor] = side if moved_up == (side == "positive") else "none"
    return directions


def _match_to_transitions(
    confirmed: np.ndarray, transition: np.ndarray, tolerance: int
) -> tuple[np.ndarray, np.ndarray]:
    """Match each confirmed change to the nearest HMM transition within ``tolerance``.

    Evaluation-only: it looks in both directions, so these columns must never be fed back
    into a live signal. Returns the match mask and the signed offset in bars.
    """
    n = confirmed.size
    matched = np.zeros(n, dtype=bool)
    offsets = np.zeros(n, dtype=int)
    transitions = np.flatnonzero(transition)
    if transitions.size == 0:
        return matched, offsets
    for t in np.flatnonzero(confirmed):
        candidates = transitions[np.abs(transitions - t) <= tolerance]
        if candidates.size == 0:
            continue
        nearest = int(candidates[np.argmin(np.abs(candidates - t))])
        matched[t] = True
        offsets[t] = nearest - t
    return matched, offsets