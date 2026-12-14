"""
Online (live-safe) regime detection.

Two ideas are separated here, and deliberately so.

**1. Filtered vs smoothed posteriors.**  The forward filter maintains
``alpha_t = P(z_t | y_1..y_t)``. It is *causal*: to read the regime at bar ``T`` you
need nothing beyond bar ``T``. The backward pass (Baum-Welch smoothing) instead
computes ``P(z_t | y_1..y_T)`` and is a research convenience for plotting. Any
production signal must come from the filtered posterior. This module only ever emits
``posterior_type='filtered'``; the smoothed path is available as an explicitly named
research accessor.

**2. Recursive-indicator truncation.**  EMA / RMA (hence RSI, ATR, ADX, MACD signal)
are infinite-recursion filters, so recomputing them from a truncated window is not
bit-identical to recomputing them from all history. The detector therefore keeps a
rolling candle buffer of ``detection.history_bars`` (default 2000 bars ~= 20.8 days).
Fixed-window features are exact at any buffer size; the recursive ones carry an error
bounded by ``(1 - alpha)^m * |seed_gap|``, which at 2000 bars is below 1e-8 relative
for every indicator used here. :func:`recursive_truncation_bound` returns the bound and
``tests/test_no_leakage.py`` asserts the measured deviation.

The HMM stage itself is *exactly* incremental: :class:`OnlineRegimeFilter` carries the
forward posterior forward in O(1) per new bar, so an unattended live process never has
to re-run the whole filter.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config, load_config, resolve_path
from .features import FeatureBundle, compute_features
from .hmm_model import (
    RegimeModel,
    _log_emission,
    _logsumexp,
    forward_filter,
    smoothed_posteriors,
)
from .regime_interpreter import build_probability_payload

# ======================================================================================
# Exact streaming forward filter
# ======================================================================================
@dataclass
class OnlineRegimeFilter:
    """Exactly-resumable causal forward filter for one HMM.

    ``step()`` accepts one scaled observation and returns the filtered posterior.
    Because the HMM forward recursion is Markov in ``alpha``, feeding the same
    sequence through ``step()`` or through :func:`forward_filter` yields identical
    results - :meth:`self_test` proves it.
    """

    n_components: int
    transmat: np.ndarray
    startprob: Optional[np.ndarray] = None
    log_trans: np.ndarray = field(init=False)
    alpha: Optional[np.ndarray] = None
    n_steps: int = 0
    log_predictive_total: float = 0.0

    def __post_init__(self) -> None:
        self.transmat = np.asarray(self.transmat, dtype="float64")
        self.log_trans = np.log(np.clip(self.transmat, 1e-300, None))
        if self.startprob is not None:
            sp = np.asarray(self.startprob, dtype="float64").ravel()
            if sp.size != self.n_components:
                raise ValueError(f"startprob has {sp.size} entries, expected {self.n_components}")
            sp = np.clip(sp, 1e-300, None)
            self.startprob = sp / sp.sum()
        else:
            self.startprob = np.full(self.n_components, 1.0 / self.n_components, dtype="float64")
        if self.alpha is None:
            self.alpha = self.startprob.copy()

    @classmethod
    def from_model(cls, model: RegimeModel) -> "OnlineRegimeFilter":
        # MUST start from the fitted start distribution, not a uniform prior: the batch
        # reference in forward_filter() multiplies startprob_ by the first emission, so
        # any other initial distribution would make self_test() disagree.
        return cls(
            n_components=model.n_components,
            transmat=np.asarray(model.hmm.transmat_),
            startprob=np.asarray(model.hmm.startprob_),
        )

    def step(self, log_emission: np.ndarray) -> np.ndarray:
        """Advance one bar. ``log_emission`` is ``(K,)`` in log space.

        The first step deliberately skips the transition matrix and uses
        ``P(z_1) = startprob``, mirroring the batch ``forward_filter`` convention
        exactly. That equivalence is what :meth:`self_test` asserts.
        """
        log_emission = np.asarray(log_emission, dtype="float64").ravel()
        if log_emission.size != self.n_components:
            raise ValueError(
                f"Expected {self.n_components} emission log-probs, got {log_emission.size}"
            )
        if self.n_steps == 0:
            log_pred = np.log(self.startprob)
        else:
            log_pred = _logsumexp(
                np.log(np.clip(self.alpha, 1e-300, None))[:, None] + self.log_trans, axis=0
            )
        log_pred = log_pred + log_emission
        norm = float(_logsumexp(log_pred))
        self.alpha = np.exp(log_pred - norm)
        self.n_steps += 1
        self.log_predictive_total += norm
        return self.alpha.copy()

    def step_observation(self, model: RegimeModel, x: np.ndarray) -> np.ndarray:
        """Convenience: compute the emission term for ``x`` then advance one bar."""
        values = np.asarray(x, dtype="float64").reshape(1, -1)
        log_b = _log_emission(model.hmm, values)[0]
        return self.step(log_b)

    def reset(self) -> None:
        self.alpha = np.asarray(self.startprob, dtype="float64").copy()
        self.n_steps = 0
        self.log_predictive_total = 0.0

    def self_test(self, model: RegimeModel, X: np.ndarray) -> float:
        """Max |streaming - batch| over a sequence. Should be ~1e-12."""
        self.reset()
        streamed = np.empty((len(X), self.n_components), dtype="float64")
        for t, row in enumerate(np.asarray(X, dtype="float64")):
            streamed[t] = self.step_observation(model, row)
        batch, _ = forward_filter(model.hmm, X)
        self.reset()
        return float(np.abs(streamed - batch).max())


def recursive_truncation_bound(alpha: float, buffer_bars: int, seed_gap: float = 1.0) -> float:
    """Upper bound on the truncation error of a recursive filter.

    For ``y_t = (1-a) y_{t-1} + a x_t`` the difference between a filter started from an
    arbitrary seed and one that has forgotten its seed after ``m`` steps is bounded by
    ``(1 - a)^m * |y_seed - y_seed'|,`` which is what this returns.
    """
    if buffer_bars <= 0:
        return float(seed_gap)
    return float((1.0 - alpha) ** buffer_bars * abs(seed_gap))


# ======================================================================================
# Detector
# ======================================================================================
class RegimeDetector:
    """Loads a trained :class:`~src.hmm_model.RegimeModel` and serves live readings."""

    def __init__(
        self,
        model: RegimeModel,
        cfg: Optional[Config] = None,
        *,
        history_bars: Optional[int] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg or Config(model.config)
        self.history_bars = int(
            history_bars
            if history_bars is not None
            else self.cfg.get("detection.history_bars", 2000)
        )
        self.snapshot = np.asarray(model.hmm.startprob_, dtype="float64")
        self.filter_state: Optional[np.ndarray] = self.snapshot.copy()
        self.n_consumed = 0
        self._last_seen: Optional[pd.Timestamp] = None

    # -- construction ----------------------------------------------------------
    @classmethod
    def load(
        cls,
        model_path: str = "models/hmm_model.pkl",
        config_path: Optional[str] = None,
        **kwargs: Any,
    ) -> "RegimeDetector":
        model = RegimeModel.load(model_path)
        cfg = load_config(config_path) if config_path else Config(model.config)
        return cls(model, cfg, **kwargs)

    # -- feature stage ---------------------------------------------------------
    def build_features(self, ohlcv: pd.DataFrame) -> FeatureBundle:
        """Compute the causal feature set on the retained candle buffer.

        Only the tail of the buffer is kept, which is all a live process ever has.
        """
        frame = ohlcv
        if self.history_bars and len(frame) > self.history_bars:
            frame = frame.iloc[-self.history_bars:]
        return compute_features(frame, self.cfg)

    # -- batch detection (live-safe) ------------------------------------------
    def detect(self, ohlcv: pd.DataFrame, *, include_smoothed: bool = False) -> pd.DataFrame:
        """Filtered (live-safe) regime series for every bar in ``ohlcv``.

        Parameters
        ----------
        include_smoothed:
            When ``True`` the returned frame *also* carries research-only smoothed
            columns, each explicitly suffixed ``_smoothed_RESEARCH_ONLY``.
        """
        bundle = self.build_features(ohlcv)
        if bundle.n_rows == 0:
            raise ValueError("No usable feature rows - is the input long enough for warm-up?")

        features = bundle.frame.loc[:, self.model.feature_names]
        X = self.model.scale(features)
        filtered = forward_filter(self.model.hmm, X)[0]
        states = np.argmax(filtered, axis=1)

        out = pd.DataFrame(index=bundle.frame.index)
        out.index.name = "timestamp"
        labels = self.model.regime_labels
        keys = self.model.regime_keys
        out["filtered_state"] = states
        out["filtered_state_key"] = [keys.get(int(s), "SIDEWAYS") for s in states]
        out["regime_label"] = [labels.get(int(s), f"State {int(s)}") for s in states]
        out["regime_key"] = out["filtered_state_key"]
        out["state_probability"] = filtered[np.arange(len(states)), states]
        top2 = np.partition(filtered, -2, axis=1)[:, -2] if filtered.shape[1] > 1 else filtered.max(axis=1)
        out["confidence"] = out["state_probability"].to_numpy()
        out["confidence_gap"] = out["confidence"].to_numpy() - top2
        for s in range(filtered.shape[1]):
            out[f"p_state_{s}"] = filtered[:, s]
        out["posterior_type"] = "filtered"

        if include_smoothed:
            smoothed = smoothed_posteriors(self.model.hmm, X)
            s_states = np.argmax(smoothed, axis=1)
            out["smoothed_state_RESEARCH_ONLY"] = s_states
            out["smoothed_regime_RESEARCH_ONLY"] = [
                labels.get(int(s), f"State {int(s)}") for s in s_states
            ]
            out["smoothed_probability_RESEARCH_ONLY"] = smoothed[np.arange(len(s_states)), s_states]
            out["posterior_type_smoothed"] = "smoothed (uses future observations - research only)"

        if "close" in ohlcv.columns:
            close = ohlcv["close"].astype("float64").reindex(out.index)
            out["close"] = close.to_numpy()
        return out

    # -- the headline output ---------------------------------------------------
    def detect_current_regime(
        self,
        ohlcv: pd.DataFrame,
        *,
        filter_state: Optional[np.ndarray] = None,
        after: Optional[pd.Timestamp] = None,
    ) -> Dict[str, Any]:
        """The live-safe regime at the most recent candle.

        The posterior is produced by the causal forward filter over the supplied
        history, so nothing after the final candle influences the result.

        Parameters
        ----------
        filter_state:
            A carried posterior from :meth:`start_stream`/:meth:`step_stream`. Only
            use this when ``ohlcv`` contains **only bars newer than the one that
            produced that state**, otherwise the recursion re-consumes the same bars
            twice and the reading is wrong. Pass ``None`` (the default) to filter the
            whole history from the start distribution, which is always correct.
        after:
            When given, bars up to and including this timestamp are dropped before
            filtering, so a carried ``filter_state`` is combined safely.
        """
        bundle = self.build_features(ohlcv)
        if bundle.n_rows == 0:
            raise ValueError("Not enough history to build features for the latest candle")

        features = bundle.frame.loc[:, self.model.feature_names]
        if after is not None:
            features = features.loc[features.index > after]
            if len(features) == 0:
                raise ValueError(f"No candles newer than {after}")
        X = self.model.scale(features)

        # If a carried filter state covers the history, reuse it exactly; otherwise
        # start from the model's start distribution.
        alpha, _ = forward_filter(
            self.model.hmm, X, initial_posterior=filter_state
        )
        posterior = alpha[-1]
        state = int(np.argmax(posterior))

        row = bundle.frame.iloc[-1]
        timestamp = bundle.frame.index[-1]
        payload = build_probability_payload(
            state, posterior, self.model, self.cfg,
            timestamp=timestamp, feature_row=row,
        )
        payload["posterior_type"] = "filtered"
        payload["signal_scope"] = "live-safe (uses candles <= timestamp only)"
        payload["history_bars_used"] = int(bundle.n_rows)
        payload["history_window_bars"] = int(self.history_bars)
        payload["n_features"] = int(len(self.model.feature_names))
        payload["feature_names"] = list(self.model.feature_names)
        payload["confidence_interval"] = None  # no bootstrap band; see README limitation
        if "close" in ohlcv.columns:
            last_close = ohlcv["close"].astype("float64").reindex([timestamp])
            payload["price"] = None if last_close.empty or pd.isna(last_close.iloc[0]) else float(last_close.iloc[0])
        return payload

    # -- historical point-in-time query ---------------------------------------
    def regime_at(
        self,
        ohlcv: pd.DataFrame,
        timestamp: Any,
        *,
        include_smoothed: bool = False,
        include_future_outcomes: bool = True,
    ) -> Dict[str, Any]:
        """The regime that was live at ``timestamp``, using only information available then.

        This is the "what did the detector say at 2024-03-01 14:15?" query. It answers
        the question **causally**: the candle series is truncated at the target bar
        before anything is computed, so no bar after ``timestamp`` can influence the
        result. That is enforced structurally rather than relying on the filtered
        posterior happening to be prefix-stable.

        Notes
        -----
        * The answer is the **filtered** posterior ``P(z_T | y_1..y_T)``. A smoothed
          posterior at T would be conditioned on bars after T and is therefore
          look-ahead; it is only attached when ``include_smoothed=True``, under keys
          suffixed ``_RESEARCH_ONLY``.
        * Unlike :meth:`detect`, this uses the **whole** history up to T rather than
          the trailing ``detection.history_bars`` buffer, so the answer matches the
          training-time series exported to ``regime_predictions.csv``.
        * A request that does not land exactly on a candle is resolved to the most
          recent bar at or before it, and the payload reports the offset.
        * Because the recursion here starts at the beginning of the dataset, the
          posterior can differ slightly from a long-running live process whose buffer
          rolled over and left the filter starting cold at its buffer boundary. Both
          are live-safe; this one is the reading that matches the trained model.
        """
        if ohlcv is None or len(ohlcv) == 0:
            raise ValueError("No OHLCV data supplied")

        index = ohlcv.index
        if not isinstance(index, pd.DatetimeIndex):
            raise TypeError("OHLCV must be indexed by a DatetimeIndex")

        requested = pd.Timestamp(timestamp)
        if requested.tzinfo is None:
            requested = requested.tz_localize(index.tz or "UTC")
        else:
            requested = requested.tz_convert(index.tz or "UTC")

        if requested < index[0]:
            raise ValueError(
                f"{requested.isoformat()} is before the first candle "
                f"({index[0].isoformat()})"
            )
        if requested > index[-1]:
            raise ValueError(
                f"{requested.isoformat()} is after the last candle "
                f"({index[-1].isoformat()})"
            )

        # Resolve to the most recent bar at or before the request.
        position = int(index.searchsorted(requested, side="right")) - 1
        if position < 0:
            raise ValueError(
                f"{requested.isoformat()} is before the first candle "
                f"({index[0].isoformat()})"
            )
        target = index[position]

        # ---- truncate FIRST: nothing after `target` can be seen from here on ----
        history = ohlcv.iloc[: position + 1]
        # Full history, not the trailing live buffer, so this matches the training run.
        bundle = compute_features(history, self.cfg)
        if bundle.n_rows == 0:
            raise ValueError(
                "Not enough history to build features at "
                f"{target.isoformat()}. The first usable bar is "
                f"{index[0].isoformat()}; feature warm-up needs a few hundred bars."
            )
        if target not in bundle.frame.index:
            # Inside the feature warm-up window: no regime exists for this bar yet.
            first_usable = bundle.frame.index[0]
            raise ValueError(
                f"{target.isoformat()} falls inside the feature warm-up window. "
                f"The first bar with a regime is {first_usable.isoformat()}."
            )

        features = bundle.frame.loc[:, self.model.feature_names]
        X = self.model.scale(features)
        alpha, _ = forward_filter(self.model.hmm, X)
        posterior = alpha[-1]
        state = int(np.argmax(posterior))

        row = bundle.frame.iloc[-1]
        payload = build_probability_payload(
            state, posterior, self.model, self.cfg,
            timestamp=target, feature_row=row,
        )

        payload["posterior_type"] = "filtered"
        payload["signal_scope"] = (
            "live-safe: candles at or before the requested timestamp only"
        )
        payload["requested_timestamp"] = str(requested)
        payload["exact_bar"] = bool(requested == target)
        payload["offset_minutes"] = float((requested - target).total_seconds() / 60.0)
        payload["n_bars_filtered"] = int(len(features))
        payload["n_features"] = int(len(self.model.feature_names))
        payload["feature_values"] = {
            str(k): (None if pd.isna(v) else float(v))
            for k, v in row.items()
            if isinstance(v, (int, float, np.floating, np.integer))
        }

        if "close" in ohlcv.columns:
            close = ohlcv["close"].astype("float64")
            at_bar = close.reindex([target])
            if not at_bar.empty and not pd.isna(at_bar.iloc[0]):
                payload["price"] = float(at_bar.iloc[0])
                # Flag when the bar before this one is more than 1.5x the modal bar
                # interval away, i.e. the target sits next to a gap in the data.
                # Compare Timedeltas: the index's stored resolution is not guaranteed
                # to match Timedelta.value's nanoseconds, so mixing them is a trap.
                if position > 0 and len(index) > 2:
                    modal = pd.Series(index).diff().dropna().median()
                    actual = index[position] - index[position - 1]
                    payload["preceded_by_gap"] = bool(
                        pd.notna(modal) and modal > pd.Timedelta(0) and actual > 1.5 * modal
                    )

        # ---- optional research-only comparisons ------------------------------
        if include_smoothed:
            smoothed = smoothed_posteriors(self.model.hmm, X)
            s_state = int(np.argmax(smoothed[-1]))
            payload["smoothed_regime_RESEARCH_ONLY"] = self.model.regime_labels.get(
                s_state, f"State {s_state}"
            )
            payload["smoothed_probability_RESEARCH_ONLY"] = float(smoothed[-1][s_state])
            payload["smoothed_note"] = (
                "uses observations after the requested timestamp - look-ahead, "
                "shown for comparison only"
            )

        if include_future_outcomes and "close" in ohlcv.columns:
            payload.update(self._future_outcomes_at(ohlcv, position))

        return payload

    def _future_outcomes_at(self, ohlcv: pd.DataFrame, position: int) -> Dict[str, Any]:
        """Forward returns *after* the target bar. Evaluation only, never a signal.

        Every key is suffixed ``_FUTURE_INFO`` so it cannot be mistaken for something
        the filter knew at the time.
        """
        out: Dict[str, Any] = {}
        horizons = self.cfg.get("evaluation.future_horizons", {}) or {}
        if not horizons:
            return out
        close = ohlcv["close"].astype("float64")
        start = float(close.iloc[position])
        if not np.isfinite(start) or start <= 0:
            return out
        for label, bars in horizons.items():
            bars = int(bars)
            end = position + bars
            if end >= len(close):
                out[f"forward_return_{label}_FUTURE_INFO"] = None
                continue
            finish = float(close.iloc[end])
            out[f"forward_return_{label}_FUTURE_INFO"] = (
                None if not np.isfinite(finish) or finish <= 0
                else float(finish / start - 1.0)
            )
        return out

    # -- incremental live updates --------------------------------------------
    def start_stream(self) -> None:
        """(Re)start the carried filter. Discards any previously consumed history."""
        self.filter_state = np.asarray(self.model.hmm.startprob_, dtype="float64").copy()
        self.n_consumed = 0
        self._last_seen = None

    def step_stream(self, ohlcv_tail: pd.DataFrame) -> Dict[str, Any]:
        """Advance the carried filter by *new* bars and return the fresh reading.

        ``ohlcv_tail`` must contain the newly closed candles plus enough preceding
        history to recompute the feature stage (the HMM stage itself is O(1)).

        Only rows newer than the last bar already consumed are pushed through the
        recursion. Older rows are still used to build features (recursive indicators
        need context) but are *not* re-consumed, otherwise every call would re-apply
        the whole history on top of the carried posterior and the filter would
        double-count it.
        """
        bundle = self.build_features(ohlcv_tail)
        if bundle.n_rows == 0:
            raise ValueError("Tail history too short for feature warm-up")

        frame = bundle.frame.loc[:, self.model.feature_names]
        if self._last_seen is not None:
            fresh = frame.index > self._last_seen
            if not fresh.any():
                raise ValueError(
                    f"No new bars: every timestamp in the tail is <= the last consumed bar "
                    f"({self._last_seen})."
                )
            n_new = int(fresh.sum())
            frame = frame.loc[fresh]
        else:
            n_new = len(frame)

        X = self.model.scale(frame)
        alpha, _ = forward_filter(self.model.hmm, X, initial_posterior=self.filter_state)
        posterior = alpha[-1]
        self.filter_state = posterior.copy()
        self.n_consumed += n_new
        self._last_seen = frame.index[-1]

        state = int(np.argmax(posterior))
        row = bundle.frame.loc[self._last_seen]
        payload = build_probability_payload(
            state, posterior, self.model, self.cfg,
            timestamp=self._last_seen, feature_row=row,
        )
        payload["posterior_type"] = "filtered"
        payload["bars_consumed_total"] = int(self.n_consumed)
        payload["new_bars_consumed"] = int(n_new)
        return payload


# ======================================================================================
# Module-level convenience API (brief §12)
# ======================================================================================
def detect_current_regime(
    data: str | pd.DataFrame,
    model_path: str = "models/hmm_model.pkl",
    config_path: Optional[str] = None,
    *,
    detector: Optional[RegimeDetector] = None,
    include_research: bool = False,
) -> Dict[str, Any]:
    """Detect the current BTC/USDT regime.

    Parameters
    ----------
    data:
        Either a path to a CSV/Parquet OHLCV file or an in-memory ``DatetimeIndex``-ed
        OHLCV frame. Nothing is downloaded.
    model_path:
        Path to the persisted :class:`~src.hmm_model.RegimeModel` bundle.
    detector:
        An already-loaded detector (avoids reloading the model per call).

    Returns
    -------
    dict with ``timestamp``, ``state``, ``regime``, ``probabilities``, ``confidence``
    plus the QuantNet-friendly fields described in the brief.
    """
    from .data_loader import load_ohlcv

    if detector is None:
        detector = RegimeDetector.load(model_path, config_path)

    if isinstance(data, (str,)):
        frame, _ = load_ohlcv(data, detector.cfg)
    elif isinstance(data, pd.DataFrame):
        frame = data
    else:
        raise TypeError("`data` must be a file path or a pandas DataFrame")

    payload = detector.detect_current_regime(frame)

    if include_research:
        research = detector.detect(frame, include_smoothed=True)
        payload["research_only"] = {
            "smoothed_regime": str(research["smoothed_regime_RESEARCH_ONLY"].iloc[-1]),
            "smoothed_probability": float(research["smoothed_probability_RESEARCH_ONLY"].iloc[-1]),
            "filtered_regime": str(research["regime_label"].iloc[-1]),
            "note": "smoothed values use future observations and must never drive a trade",
        }
    return payload


def describe_current_regime(payload: Mapping[str, Any], width: int = 68) -> str:
    """Human-readable rendering of :func:`detect_current_regime` output."""
    line = "=" * width
    out: List[str] = [line, "CURRENT REGIME  (FILTERED - live-safe)".center(width), line]
    ts = payload.get("timestamp")
    out.append(f"Timestamp      : {ts}")
    out.append(f"State          : {payload.get('state')}")
    out.append(f"Regime label   : {str(payload.get('regime', '')).upper()}")
    out.append(f"Confidence     : {float(payload.get('confidence', 0.0)):.2%}")
    out.append(f"Second regime  : {payload.get('second_most_likely')} "
               f"({float(payload.get('second_most_likely_probability') or 0.0):.2%})")
    if payload.get("ambiguous"):
        out.append(f"AMBIGUOUS      : top-2 gap {payload.get('confidence_gap', 0.0):.2%} < threshold")
    price = payload.get("price")
    if price is not None:
        out.append(f"BTC price      : {price:,.2f}")
    vol = payload.get("volatility")
    if vol is not None:
        out.append(f"Volatility     : {float(vol):.2%} (annualized, trailing 24h realized)")
    adx = payload.get("trend_strength")
    if adx is not None:
        out.append(f"ADX            : {float(adx):.2f}")
    out.append("-" * width)
    out.append("State probabilities (filtered posterior):")
    probs: Mapping[str, float] = payload.get("probabilities", {})
    for label, p in probs.items():
        bar = "#" * int(round(float(p) * 34))
        out.append(f"  {label:<24.24} {float(p):6.2%} |{bar}")
    out.append(line)
    text = "\n".join(out)
    print(text)
    return text
