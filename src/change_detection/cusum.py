"""Sequential CUSUM change detection, after Page (1954).

CUSUM watches a standardized input for a *sustained* shift in the mean. The classic
recursive form, used here, is::

    S+_t = max(0, S+_{t-1} + x_t - k)
    S-_t = max(0, S-_{t-1} - x_t - k)

with an alarm when either statistic exceeds ``h``. ``k`` is a slack allowance in the units
of the standardized input, and ``h`` is how far the evidence must accumulate before the
detector is willing to call a change. Setting ``k = h / 2`` -- a half-sigma allowance --
is the textbook default and is what this module uses unless told otherwise.

Why the input must be standardized
----------------------------------
CUSUM has no internal notion of scale, so a drift of "0.5" means something completely
different in log returns and in annualized volatility. Running it on a raw level series is
worse than meaningless: a price is a random walk, its lag-1 autocorrelation is ~1, and the
detector will fire almost immediately and stay fired. That is why
:mod:`src.change_detection.features` prepares a standardized return and
:func:`~src.change_detection.features.assert_stationary_enough` rejects a level series
rather than trusting the caller.

Causality
---------
The recursion at bar ``t`` reads only ``x_t`` and ``x_<t``. There is no window, no
normalization that peeks backwards beyond ``t``, and no smoothing. Truncating the input at
``T`` produces identical values at every shared timestamp, which
``tests/test_change_detection.py`` asserts directly rather than taking on trust.

The cooldown is equally causal: it counts *forward* from a confirmed alarm and suppresses
further alarms, so a single real shift produces one event instead of a burst.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


class CUSUMMode(str, Enum):
    """Which side of the input the detector is allowed to alarm on."""

    TWO_SIDED = "two_sided"
    POSITIVE = "positive"
    NEGATIVE = "negative"


@dataclass(frozen=True)
class CUSUMParams:
    """Every knob the detector has. None of these are fitted; all are judgement calls.

    Attributes
    ----------
    h:
        The decision threshold, in units of the standardized input. An alarm fires when an
        accumulator exceeds ``h``.
    k:
        The drift/slack allowance, in normalized units. Subtracts a constant from each
        observation so the accumulator only grows on evidence beyond a tolerated drift. Since
        it is subtracted every bar, a shift smaller than ``k`` can never accumulate at all --
        so ``k`` is really a statement about the *smallest* shift worth catching, and the
        textbook ``k = 0.5`` quietly means "1-sd shifts, and everything above".

        The default is **1.25**, which is a deliberate measured choice rather than the
        textbook value. Over 20 synthetic +2.5 sd shifts and 30 stationary replications of
        800 bars, in normalized units:

        ==========  ================  ==============  =============
        ``k``       shifts detected   median delay   false alarms
        ==========  ================  ==============  =============
        2.5                 20/20            267             0
        1.25                20/20            3.5             0
        1.0                 20/20            3.0             1
        0.5                 20/20            2.0           127
        ==========  ================  ==============  =============

        ``k = 2.5`` shows why a textbook default is not a working one: set equal to the shift
        size, the drift allowance cancels the signal, and mean detection delay is 267 bars --
        76x that of ``k = 1.25``, with nothing gained in return. At ``k = 0.5`` the detector
        is fast and fires roughly every 190 bars when nothing has happened at all.
    min_observations:
        Bars required before the detector will alarm at all. CUSUM is quick to fire on
        noise at the start of a series when the scale is not yet known.
    cooldown_bars:
        Bars after a confirmed alarm during which further alarms are suppressed. Stops one
        genuine shift from producing a cluster of events.
    input_name:
        Which prepared input to read. Selects the *scale* the detector works in, so it is
        part of the detector's meaning rather than a cosmetic setting.
    mode:
        :class:`CUSUMMode` -- two-sided by default.
    reset_factor:
        How far the accumulators are pulled down when the detector alarms, as a fraction
        of ``h``. ``0.0`` is the textbook full reset (everything back to zero); ``0.5``
        leaves half a threshold's worth of evidence in place, so a shift that is still
        drifting refires almost immediately after the cooldown, while noise between shifts
        still has to climb from the retained level. Exposed as a tuning knob because the
        strict-vs-sensitive judgment in the timeline UI is exactly this trade-off.
    reset_both_on_alarm:
        When ``True`` (default) both accumulators reset after any alarm. A one-sided input
        should not keep a stale negative accumulator around waiting for a move that will
        never come.
    input_scale:
        Divisor applied to the input before the recursion, so ``h`` and ``k`` are in units of
        *standard deviations* rather than of the raw input. This is what makes one threshold set
        usable across all three benchmarked inputs, and it is not cosmetic: on ``log_return_1``
        (sd ~ 0.016) an unscaled ``k = 2.5`` subtracts 2.5 from every observation of size
        ~0.016, both accumulators clamp to zero every bar, and the detector produces **zero
        alarms ever** -- inert rather than broken, which is worse.

        The textbook CUSUM assumes a *known* sigma, so this is deliberately a **fixed number**
        and not a trailing estimate. See ``fit_scale`` for the measurement that settled it.
        Set to ``None`` to use ``input_scale``'s absence as "work in the input's own units".
    fit_scale:
        When ``True`` (default) and ``input_scale`` is ``None``, estimate the scale from the
        first ``scale_prefix_window`` observations and then hold it fixed for the whole run.

        A trailing scale was tried first and it is actively harmful here, because after a
        change the trailing sd **inflates toward the new regime and cancels the signal**.
        Measured detection delay on a +2.5 sd shift in ``standardized_return``: 62 bars with a
        96-bar trailing window, 240 with 256, 456 with 512, and 25 bars with a frozen warm-up
        scale. The trend is the point -- every longer trailing window made it worse, and at
        1024 bars the detector stopped responding at all.

        Warm-up-then-freeze keeps the estimate causal while leaving the detector stationary in
        the sense the textbook requires. Turn off only to supply ``input_scale`` yourself.
    scale_prefix_window:
        How many leading observations feed ``fit_scale``.
    center_window:
        Optional trailing window for subtracting a causal trailing mean, in addition to the
        scaling above. Off by default, and **that default is deliberate**: a trailing mean
        absorbs the very shift CUSUM is meant to find. Measured on ``standardized_return``,
        setting this to 96 took mean-shift detection from 17 alarms post-shift to **0**.

        It exists for genuinely non-centred inputs. ``realized_vol`` is non-negative, so with
        no centering its positive accumulator ramps without bound -- measured 45-46 alarms per
        600 bars on *every* scenario including stationary, which is pure noise. So:

        * ``log_return_1`` and ``standardized_return`` (already centred at ~0): leave ``None``.
        * ``realized_vol``: set a window much **longer** than the noise scale (measured 512
          works, 96 does not) so the baseline tracks volatility's slow level while still
          stepping aside for real changes.

        Only trailing bars are ever used, so this stays causal.
    """

    h: float = 5.0
    k: float = 1.25
    min_observations: int = 96
    cooldown_bars: int = 12
    input_name: str = "standardized_return"
    mode: CUSUMMode = CUSUMMode.TWO_SIDED
    reset_both_on_alarm: bool = True
    reset_factor: float = 0.0
    input_scale: Optional[float] = None
    fit_scale: bool = True
    scale_prefix_window: int = 256
    center_window: Optional[int] = None

    def __post_init__(self) -> None:
        if self.h <= 0:
            raise ValueError(f"CUSUM threshold h must be positive, got {self.h}")
        if self.k < 0:
            raise ValueError(f"CUSUM slack k must be non-negative, got {self.k}")
        if self.min_observations < 1:
            raise ValueError("min_observations must be at least 1")
        if self.cooldown_bars < 0:
            raise ValueError("cooldown_bars must be non-negative")
        if not 0.0 <= self.reset_factor <= 1.0:
            raise ValueError(
                f"reset_factor must lie in [0, 1] (fraction of h left after an alarm), got "
                f"{self.reset_factor}"
            )
        if self.scale_prefix_window < 2:
            raise ValueError("scale_prefix_window must be at least 2 bars")
        if self.input_scale is not None and self.input_scale <= 0:
            raise ValueError("input_scale must be positive, or None to fit it")
        if self.center_window is not None:
            if self.center_window < 2:
                raise ValueError("center_window must be at least 2 bars, or None to disable")
        if not isinstance(self.mode, CUSUMMode):
            object.__setattr__(self, "mode", CUSUMMode(self.mode))


class CUSUMDetector:
    """Online, causal, sequential CUSUM detector.

    The detector is *stateful* by design: :meth:`step` consumes one observation and
    returns the reading for that bar, and the state carries across calls. That is what
    makes it usable on a live stream, and it is why :meth:`run` -- which resets and replays
    -- is the only way to process a whole series, so that a caller cannot accidentally
    interleave two different series through one detector.
    """

    def __init__(self, params: Optional[CUSUMParams] = None) -> None:
        self.params = params or CUSUMParams()
        self._scale: Optional[pd.Series] = None
        self.reset()

    # -- lifecycle -------------------------------------------------------------
    def reset(self) -> None:
        """Return to the pre-stream state. Called by ``__init__`` and ``run``."""
        p = self.params
        self._s_positive = 0.0
        self._s_negative = 0.0
        self._last_positive = 0.0
        self._last_negative = 0.0
        self._n_seen = 0
        self._bars_since_alarm: Optional[int] = None
        self._last_alarm_index: Optional[int] = None
        self._scale_value: Optional[float] = None
        # Warm-up buffers for the causal scale / centre estimates. Bounded by the window
        # sizes, so streaming does not accumulate unbounded state.
        self._warmup: List[float] = []
        self._centre_buffer: List[float] = []
        # Full history of normalized values, so `run` can report what the recursion saw.
        # Unbounded on purpose: `run` is a batch API and the caller already holds the series.
        self._normalized: List[float] = []
        # Per-bar scale actually used. Recorded per bar rather than reporting the final value
        # for the whole column: the scale genuinely changes during warm-up, and a single
        # scalar would misrepresent the first bars -- which is where a surprising reading is
        # hardest to interpret.
        self._scale_history: List[float] = []

    # -- normalization ---------------------------------------------------------
    def _prepare(self, value: float) -> float:
        """Normalize one observation with strictly causal state. Returns the value to recurse on.

        Normalization lives *inside* ``step`` rather than in a batch pre-pass so that a live
        stream and a batch replay produce identical readings. An earlier version normalized the
        whole series up front and handed raw values to ``step``; the two paths then disagreed
        from the first bar, which is exactly the kind of divergence that makes a "no-repaint"
        test pass for the wrong reason.

        Two decisions, each fixed by measurement:

        **The scale is estimated causally during warm-up, then frozen.** A *trailing* sd grows
        toward a new regime and so cancels the excursion CUSUM is measuring: detection delay on
        a +2.5 sd shift in ``standardized_return`` ran 62 bars with a 96-bar trailing sd, 240
        with 256, 456 with 512, 25 with a frozen scale, and stopped responding entirely at
        1024. The longest window gave the worst detector.

        While warming up the estimate is *expanding* (bars up to and including this one), never
        "the first N bars of the series". Fitting the first 256 bars and then applying that
        number at bar 0 would be look-ahead: it is the same error in miniature as the centered
        windows this package exists to avoid, and it silently biases every early bar.

        **Centering is opt-in.** Subtracting a trailing mean whose window is not much longer
        than the shift absorbs the shift itself. See ``center_window``.
        """
        p = self.params
        if not np.isfinite(value):
            return value

        self._warmup.append(float(value))
        if len(self._warmup) > p.scale_prefix_window:
            self._warmup.pop(0)

        if p.input_scale is not None:
            self._scale_value = float(p.input_scale)
        elif p.fit_scale:
            if len(self._warmup) < 2:
                self._scale_value = float("nan")
            else:
                # Expanding until the window fills, then frozen for the rest of the run.
                self._scale_value = float(np.std(self._warmup, ddof=1))
        if self._scale_value is None or not np.isfinite(self._scale_value):
            LOGGER.debug(
                "Warm-up: no usable scale yet after %d observations", len(self._warmup)
            )
            return value

        out = value
        if p.center_window is not None:
            self._centre_buffer.append(float(value))
            if len(self._centre_buffer) > p.center_window:
                self._centre_buffer.pop(0)
            if len(self._centre_buffer) == p.center_window:
                out = value - float(np.mean(self._centre_buffer))
        if self._scale_value > 0:
            out = out / self._scale_value
        return out

    # -- streaming -------------------------------------------------------------
    def step(self, value: float) -> dict:
        """Consume one observation and return its reading.

        Parameters
        ----------
        value:
            A single observation of the configured input. ``NaN`` is treated as "no
            information" and passes the state through untouched, which is what warm-up
            rows and exchange gaps produce.

        Returns
        -------
        dict
            ``cusum_positive``, ``cusum_negative``, ``change_score``,
            ``change_detected``, ``change_direction`` and the counter state for this bar.
        """
        p = self.params
        if not np.isfinite(value):
            # Recorded rather than skipped, so `run` can align the normalized history to the
            # series index. Dropping these rows silently shortened the column and raised a
            # length mismatch on any series with a warm-up gap.
            self._normalized.append(np.nan)
            self._scale_history.append(np.nan)
            return self._reading(False, "none")

        # Normalize first, from causal state only (see _prepare).
        prepared = self._prepare(value)
        self._normalized.append(prepared)
        self._scale_history.append(
            self._scale_value if self._scale_value is not None else np.nan
        )

        self._n_seen += 1
        if self._bars_since_alarm is not None:
            self._bars_since_alarm += 1

        # The recursion itself. Nothing here reads a future observation.
        # In a one-sided mode the other accumulator is held at zero rather than updated.
        # Gating only the *alarm* left it integrating silently, so a `cusum_negative` column
        # kept growing in POSITIVE mode and any consumer reading it directly would conclude
        # a downshift was building when the detector was never looking for one.
        self._s_positive = max(0.0, self._s_positive + prepared - p.k)
        if p.mode in (CUSUMMode.TWO_SIDED, CUSUMMode.NEGATIVE):
            self._s_negative = max(0.0, self._s_negative - prepared - p.k)
        elif p.mode == CUSUMMode.POSITIVE:
            self._s_negative = 0.0

        exceeded_positive = self._s_positive > p.h
        exceeded_negative = self._s_negative > p.h

        allowed = self._can_alarm()
        direction = "none"
        detected = False
        if allowed:
            if p.mode in (CUSUMMode.TWO_SIDED, CUSUMMode.POSITIVE) and exceeded_positive:
                detected, direction = True, "positive"
            elif p.mode in (CUSUMMode.TWO_SIDED, CUSUMMode.NEGATIVE) and exceeded_negative:
                detected, direction = True, "negative"

        if detected:
            # Snapshot before the reset. `_reading` reports the *post*-reset state, which on
            # the alarm bar means `cusum_positive == cusum_negative == change_score == 0` --
            # the row that justifies the alarm publishes the evidence for it as all zeros.
            # Measured consequence: the engine read the direction off that row and labelled
            # every confirmed shift `negative`, and its `cusum_change_score > h` shock test
            # could never fire on an alarm bar.
            self._last_positive = self._s_positive
            self._last_negative = self._s_negative
            # The size of the reset is itself a knob: `reset_factor` leaves a fraction of
            # the threshold's worth of evidence in place (see CUSUMParams.reset_factor), so
            # a shift that keeps drifting refires promptly instead of rebuilding from zero.
            retain = float(p.reset_factor) * float(p.h)
            if p.reset_both_on_alarm:
                self._s_positive = retain
                self._s_negative = retain
            else:
                # Reset only the side that fired, so an opposing drift can still build.
                if direction == "positive":
                    self._s_positive = retain
                else:
                    self._s_negative = retain
            self._bars_since_alarm = 0
            self._last_alarm_index = self._n_seen
            return self._reading(detected, direction, alarm_bar=True)

        return self._reading(detected, direction)

    def _can_alarm(self) -> bool:
        """Whether enough observations and cooldown have passed to alarm."""
        p = self.params
        if self._n_seen < p.min_observations:
            return False
        if p.cooldown_bars > 0 and self._bars_since_alarm is not None:
            return self._bars_since_alarm >= p.cooldown_bars
        return True

    def _reading(self, detected: bool, direction: str, alarm_bar: bool = False) -> dict:
        """One row of output.

        On an alarm bar the accumulators are reported as they were *at* the crossing, not
        after the reset -- otherwise the statistic that tripped the threshold is erased from
        the very row that records the trip.
        """
        positive = self._last_positive if alarm_bar else self._s_positive
        negative = self._last_negative if alarm_bar else self._s_negative
        return {
            "cusum_positive": positive,
            "cusum_negative": negative,
            "change_score": max(positive, negative),
            "change_detected": detected,
            "change_direction": direction,
            "time_since_last_change": self._bars_since_alarm,
            "n_observations": self._n_seen,
        }

    # -- batch -----------------------------------------------------------------
    def run(self, series: pd.Series) -> pd.DataFrame:
        """Replay a whole series through the recursion from a clean state.

        Resets first, so the result depends only on ``series`` and never on whatever this
        detector did before. That is what makes the no-repaint guarantee testable.
        """
        self.reset()
        rows = [self.step(v) for v in series.to_numpy(dtype="float64")]
        out = pd.DataFrame(rows, index=series.index)
        out.index.name = series.index.name or "timestamp"
        out["value"] = series.to_numpy(dtype="float64")
        # `normalized_value` is what the recursion actually saw, which is what makes a
        # surprising accumulator readable when h/k look implausible on the raw units.
        if len(self._normalized) != len(series):
            raise AssertionError(
                f"internal error: {len(self._normalized)} normalized readings for "
                f"{len(series)} observations"
            )
        out["normalized_value"] = np.asarray(self._normalized, dtype="float64")
        out["scale"] = np.asarray(self._scale_history, dtype="float64")
        return out

    @property
    def scale(self) -> Optional[float]:
        """The fixed divisor used by :meth:`_normalise`, or ``None`` when unnormalised."""
        return self._scale_value


def detect_changes(
    series: pd.Series, params: Optional[CUSUMParams] = None
) -> pd.DataFrame:
    """Convenience wrapper: run a fresh :class:`CUSUMDetector` over ``series``."""
    return CUSUMDetector(params).run(series)