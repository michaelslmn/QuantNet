from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.change_detection import (
    BOCPDDetector,
    BOCPDParams,
    CUSUMDetector,
    CUSUMMode,
    CUSUMParams,
    ChangeDetectionEngine,
    ChangeStatus,
    EngineParams,
    fit_prior_from_prefix,
)
from src.change_detection.features import (
    INPUT_NAMES,
    DetectorInputs,
    looks_like_price_level,
    prepare_inputs,
    reject_raw_price_column,
)
from src.change_detection.synthetic import (
    SCENARIOS,
    TRADING_NOTE,
    make_scenario,
    score_detections,
)

HMM_REGIMES = ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL")


def _series(values, start="2024-01-01"):
    index = pd.date_range(start, periods=len(values), freq="15min")
    return pd.Series(values, index=index, name="x")


def _ohlcv_from_returns(returns, price=30000.0, spread=0.001):
    """Integrate a return series into a realistic OHLCV frame.

    ``open`` is deliberately a distinct column from ``close``: making them identical makes
    the raw-price guard fire, which is correct behaviour but is not what most of these tests
    are about.
    """
    close = pd.Series(price * np.exp(np.cumsum(np.asarray(returns, dtype="float64"))))
    index = pd.date_range("2024-01-01", periods=len(close), freq="15min")
    close.index = index
    return pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close * (1.0 + spread),
            "low": close * (1.0 - spread),
            "close": close,
        },
        index=index,
    )


# --------------------------------------------------------------------------------------
# Input contract
# --------------------------------------------------------------------------------------
class TestInputContract:
    def test_input_names_are_exactly_the_three_requested(self):
        # These names are the project's public contract for this feature; renaming one is a
        # breaking change to the config, the benchmark and any saved artifact.
        assert INPUT_NAMES == ("log_return_1", "realized_vol", "standardized_return")

    def test_log_return_is_computed_from_prices(self):
        close = pd.Series(
            [100.0, 101.0, 99.5, 100.0],
            index=pd.date_range("2024-01-01", periods=4, freq="15min"),
        )
        ohlcv = pd.DataFrame(
            {
                "open": close.shift(1).fillna(close.iloc[0]),
                "high": close + 0.5,
                "low": close - 0.5,
                "close": close,
            },
        )
        prepared = prepare_inputs(ohlcv, vol_window=2)
        returns = prepared.frame["log_return_1"].dropna()
        assert returns.iloc[0] == pytest.approx(np.log(101.0 / 100.0), rel=1e-9)
        assert returns.iloc[1] == pytest.approx(np.log(99.5 / 101.0), rel=1e-9)

    def test_realized_vol_is_non_negative(self):
        vol = _ohlcv_from_returns(
            np.random.default_rng(0).normal(0, 0.002, 400)
        ).pipe(lambda f: prepare_inputs(f, vol_window=32).frame["realized_vol"].dropna())
        assert (vol >= 0).all()

    def test_raw_price_column_is_rejected(self):
        # The deterministic guard: a mean-shift detector on a price level alarms on the first
        # bar of every window and means nothing afterwards.
        close = pd.Series(
            np.linspace(100.0, 200.0, 300),
            index=pd.date_range("2024-01-01", periods=300, freq="15min"),
        )
        ohlcv = pd.DataFrame({"close": close})
        with pytest.raises(ValueError, match="raw 'close' price column"):
            reject_raw_price_column(close, source=ohlcv, input_name="log_return_1")

    def test_a_return_that_merely_coincides_is_not_rejected(self):
        # Value-equality must not fire on a genuine return series just because it happens to
        # equal some price at one bar.
        ohlcv = pd.DataFrame(
            {"open": [1.0] * 300, "close": [1.0] * 300},
            index=pd.date_range("2024-01-01", periods=300, freq="15min"),
        )
        reject_raw_price_column(pd.Series(np.linspace(-1, 1, 300)), source=ohlcv, input_name="x")

    def test_ready_mask_excludes_warmup(self):
        prepared = prepare_inputs(
            _ohlcv_from_returns(np.random.default_rng(1).normal(0, 0.002, 300)),
            vol_window=96,
        )
        assert prepared.warmup_bars > 0
        assert not prepared.ready.iloc[prepared.warmup_bars - 1]
        assert prepared.ready.iloc[prepared.warmup_bars]


# --------------------------------------------------------------------------------------
# CUSUM
# --------------------------------------------------------------------------------------
class TestCUSUM:
    def test_detects_upward_and_downward_mean_shifts_symmetrically(self):
        # k=1.0, measured over 30 stationary replications of 800 bars: ~1 false alarm per
        # 24,000 bars, against 58 for k=0.5. A tighter k makes this test "detect" sooner, but
        # only because it also invents pre-shift alarms -- the failure mode the confirmation
        # stage exists to absorb, not a property worth asserting here.
        params = CUSUMParams(k=1.0)
        medians = {}
        for label, shift in (("up", 2.5), ("down", -2.5)):
            delays = []
            for seed in range(20):
                rng = np.random.default_rng(seed)
                values = np.concatenate(
                    [rng.normal(0, 1, 600), rng.normal(shift, 1, 200)]
                )
                alarms = np.flatnonzero(
                    CUSUMDetector(params).run(_series(values)).change_detected
                )
                post = alarms[alarms >= 600]
                delays.append(post.min() - 600 if post.size else np.nan)
            assert not np.isnan(delays).any(), f"{label} shift went undetected"
            medians[label] = float(np.median(delays))

        # Symmetry is the point: a direction bias would show up as a materially different
        # median delay between the two.
        assert abs(medians["up"] - medians["down"]) <= 2.0, medians

    def test_direction_is_reported(self):
        rng = np.random.default_rng(6)
        up = np.concatenate([rng.normal(0, 1, 400), rng.normal(3.0, 1, 100)])
        out = CUSUMDetector(CUSUMParams(k=1.0)).run(_series(up))
        assert (out["change_direction"] == "positive").any()

    def test_no_repaint_on_prefix(self):
        # The guarantee that makes the detector usable live: a bar's reading may not depend
        # on bars after it. Compared column by column because `time_since_last_change` is
        # legitimately object dtype (None before the first alarm), which assert_frame_equal
        # treats as a dtype mismatch rather than an equality question.
        rng = np.random.default_rng(7)
        values = np.concatenate([rng.normal(0, 1, 500), rng.normal(3.0, 1, 300)])
        full = CUSUMDetector(CUSUMParams()).run(_series(values))
        for cut in (250, 400, 600, 700):
            prefix = CUSUMDetector(CUSUMParams()).run(_series(values[:cut]))
            for column in ("cusum_positive", "cusum_negative", "change_score", "scale"):
                # equal_nan: the first bar has no scale yet (a one-observation window has no
                # spread), so both sides are NaN there and a bare allclose calls that a
                # mismatch.
                assert np.allclose(
                    full[column].to_numpy()[:cut],
                    prefix[column].to_numpy(),
                    equal_nan=True,
                ), f"{column} repainted at cut={cut}"
            assert (
                full["change_detected"].to_numpy()[:cut]
                == prefix["change_detected"].to_numpy()
            ).all()

    def test_scale_makes_thresholds_input_independent(self):
        # Unnormalized k=2.5 against a small-scale input silently disables the detector:
        # both accumulators clamp to zero every bar and it never alarms. That failure is
        # invisible, so assert the normalized path works on a tiny-scale series.
        rng = np.random.default_rng(8)
        tiny = np.concatenate([rng.normal(0, 0.016, 600), rng.normal(0.04, 0.016, 200)])
        out = CUSUMDetector(CUSUMParams(k=0.5)).run(_series(tiny))
        assert out["change_detected"].to_numpy()[600:].any()

    def test_frozen_scale_beats_trailing_scale_on_delay(self):
        # A trailing sd grows toward a new regime and cancels the excursion. The frozen
        # warm-up scale must detect a shift materially sooner.
        rng = np.random.default_rng(9)
        values = np.concatenate([rng.normal(0, 1, 800), rng.normal(2.5, 1, 200)])
        frozen = np.flatnonzero(
            CUSUMDetector(CUSUMParams(k=0.5)).run(_series(values)).change_detected
        )
        assert frozen.size
        assert frozen.min() - 800 < 60

    def test_center_window_required_for_non_negative_input(self):
        # realized_vol is non-negative: uncentred, the positive accumulator ramps without
        # bound and alarms on every scenario including stationary.
        rng = np.random.default_rng(10)
        flat = np.abs(rng.normal(1.0, 0.05, 800)) + 0.2
        uncentred = CUSUMDetector(CUSUMParams()).run(_series(flat))
        centred = CUSUMDetector(CUSUMParams(center_window=512)).run(_series(flat))
        assert centred["change_detected"].sum() <= uncentred["change_detected"].sum()

    def test_stationary_series_rarely_alarms(self):
        rates = []
        for seed in range(6):
            values = np.random.default_rng(300 + seed).normal(0, 1, 3000)
            detected = CUSUMDetector(CUSUMParams()).run(_series(values)).change_detected
            rates.append(detected.to_numpy()[200:].mean())
        assert np.mean(rates) < 0.01

    def test_cooldown_suppresses_repeat_alarms(self):
        rng = np.random.default_rng(11)
        values = np.concatenate([rng.normal(0, 1, 400), rng.normal(5.0, 1, 300)])
        long_cool = CUSUMDetector(CUSUMParams(k=0.5, cooldown_bars=50)).run(_series(values))
        short_cool = CUSUMDetector(CUSUMParams(k=0.5, cooldown_bars=0)).run(_series(values))
        assert long_cool["change_detected"].sum() <= short_cool["change_detected"].sum()

    def test_one_sided_mode_ignores_the_other_side(self):
        rng = np.random.default_rng(12)
        up = np.concatenate([rng.normal(0, 1, 400), rng.normal(3.0, 1, 150)])
        out = CUSUMDetector(CUSUMParams(k=0.5, mode=CUSUMMode.POSITIVE)).run(_series(up))
        assert (out["cusum_negative"].fillna(0) == 0).all()

    def test_nan_passes_through_without_alarming(self):
        values = np.full(300, np.nan)
        out = CUSUMDetector(CUSUMParams()).run(_series(values))
        assert not out["change_detected"].any()

    def test_rejects_invalid_parameters(self):
        with pytest.raises(ValueError):
            CUSUMParams(h=0)
        with pytest.raises(ValueError):
            CUSUMParams(k=-1)
        with pytest.raises(ValueError):
            CUSUMParams(input_scale=0.0)
        with pytest.raises(ValueError):
            CUSUMParams(center_window=1)

    def test_reset_makes_run_repeatable(self):
        values = _series(np.random.default_rng(13).normal(0, 1, 400))
        detector = CUSUMDetector(CUSUMParams())
        first = detector.run(values)
        second = detector.run(values)
        pd.testing.assert_frame_equal(first, second)

    def test_reset_factor_retains_a_fraction_of_h(self):
        """After an alarm the accumulator keeps exactly ``reset_factor * h``.

        This is the knob that distinguishes STRICT (full reset to zero) from MEDIUM and
        SENSITIVE (half a threshold of evidence retained), so the Timeline presets are
        meaningless without it. The alarm bar itself still reports the *pre-reset*
        snapshot; the retained level is visible in the detector's state immediately after.
        """
        params = CUSUMParams(
            h=4.0, k=0.0, reset_factor=0.5, min_observations=1, cooldown_bars=0,
            input_scale=1.0, fit_scale=False,
        )
        detector = CUSUMDetector(params)
        # k=0, fixed scale 1.0, input +2 per bar: s+ = 2, 4, 6 -> alarms on bar 3 (6 > 4).
        readings = [detector.step(2.0) for _ in range(3)]
        assert readings[-1]["change_detected"] is True
        # The row that justifies the alarm publishes the crossing values, not zeros.
        assert readings[-1]["cusum_positive"] == pytest.approx(6.0)
        # The state right after the alarm holds the retained fraction: 0.5 * 4.0 = 2.0.
        assert detector._s_positive == pytest.approx(2.0)
        assert detector._s_negative == pytest.approx(2.0)
        # Bar 4 continues from the retained level (2 + 2 = 4, not > h, no alarm).
        fourth = detector.step(2.0)
        assert fourth["change_detected"] is False
        assert detector._s_positive == pytest.approx(4.0)

        # reset_factor = 0.0 (STRICT) resets to exactly zero.
        strict = CUSUMDetector(
            CUSUMParams(
                h=4.0, k=0.0, reset_factor=0.0, min_observations=1, cooldown_bars=0,
                input_scale=1.0, fit_scale=False,
            )
        )
        for _ in range(3):
            strict.step(2.0)
        assert strict._s_positive == pytest.approx(0.0)

        # Out-of-range values are rejected at construction, not silently clamped.
        with pytest.raises(ValueError):
            CUSUMParams(reset_factor=1.5)
        with pytest.raises(ValueError):
            CUSUMParams(reset_factor=-0.1)

    def test_streaming_step_matches_batch_run(self):
        values = _series(np.random.default_rng(14).normal(0, 1, 300))
        params = CUSUMParams()
        batch = CUSUMDetector(params).run(values)
        detector = CUSUMDetector(params)
        rows = [detector.step(v) for v in values.to_numpy()]
        streamed = pd.DataFrame(rows)
        for column in ("cusum_positive", "cusum_negative", "change_score"):
            assert np.allclose(streamed[column], batch[column].to_numpy())


# --------------------------------------------------------------------------------------
# BOCPD
# --------------------------------------------------------------------------------------
class TestBOCPD:
    def test_posterior_is_a_distribution(self):
        values = _series(np.random.default_rng(20).normal(0, 1, 600))
        detector = BOCPDDetector(BOCPDParams())
        detector.run(values, keep_posterior=True)
        posterior = detector.run_length_posterior
        assert posterior.shape[0] == detector.params.max_run_length
        assert posterior.sum() == pytest.approx(1.0, abs=1e-9)
        assert (posterior >= 0).all()

    def test_change_probability_is_a_probability(self):
        values = _series(np.random.default_rng(21).normal(0, 1, 600))
        out = BOCPDDetector(BOCPDParams()).run(values)
        probability = out["bocpd_change_probability"].dropna()
        assert ((probability >= 0) & (probability <= 1)).all()

    def test_no_repaint_on_prefix(self):
        rng = np.random.default_rng(22)
        values = np.concatenate([rng.normal(0, 1, 500), rng.normal(2.5, 1, 300)])
        full = BOCPDDetector(BOCPDParams()).run(_series(values))
        for cut in (300, 500, 650):
            prefix = BOCPDDetector(BOCPDParams()).run(_series(values[:cut]))
            assert np.allclose(
                full["bocpd_change_probability"].to_numpy()[:cut],
                prefix["bocpd_change_probability"].to_numpy(),
            )

    def test_detects_variance_shift(self):
        # Variance shifts keep contradicting every run hypothesis, which is where BOCPD is
        # strong and CUSUM is blind.
        rng = np.random.default_rng(23)
        values = np.concatenate([rng.normal(0, 1, 800), rng.normal(0, 6, 400)])
        out = BOCPDDetector(BOCPDParams()).run(_series(values))
        assert out["bocpd_change_probability"].to_numpy()[800:].max() >= 0.05

    def test_prior_fit_is_scale_invariant(self):
        # The textbook NIG(1,1,0,1) prior has a predictive sd of ~1.41, which is wrong by two
        # orders of magnitude for a log_return-scale series. Fitting the prior to the data's
        # scale must make the readings identical at any overall scale.
        rng = np.random.default_rng(24)
        values = np.concatenate([rng.normal(0, 1, 800), rng.normal(2.5, 1, 400)])
        window = BOCPDParams().prior_prefix_window
        coarse = BOCPDDetector(BOCPDParams()).run(_series(values))
        fine = BOCPDDetector(BOCPDParams()).run(_series(values * 0.01))

        # After the warm-up the readings must be identical to floating-point noise at any
        # overall scale.
        assert np.allclose(
            coarse["bocpd_change_probability"].to_numpy()[window:],
            fine["bocpd_change_probability"].to_numpy()[window:],
        )

        # The warm-up bars themselves are *not* scale invariant, and cannot be: they run on
        # the configured unit-scale prior, which is exactly the guess the warm-up exists to
        # replace. Asserted rather than left implicit, because "why are the first 256 bars
        # different?" is the obvious question this design invites.
        assert not np.allclose(
            coarse["bocpd_change_probability"].to_numpy()[:window],
            fine["bocpd_change_probability"].to_numpy()[:window],
        )

    def test_stationary_false_alarm_rate_is_low(self):
        rates = []
        for seed in range(8):
            values = _series(np.random.default_rng(400 + seed).normal(0, 1, 3000))
            detected = BOCPDDetector(BOCPDParams()).run(values).change_detected
            rates.append(detected.to_numpy()[200:].mean())
        assert np.mean(rates) < 0.02

    def test_fit_prior_from_prefix_matches_scale(self):
        values = np.random.default_rng(25).normal(10.0, 0.25, 500)
        overrides = fit_prior_from_prefix(values, window=256)
        assert overrides["prior_mu"] == pytest.approx(10.0, abs=0.1)
        assert overrides["prior_kappa"] == 4.0
        assert overrides["prior_beta"] > 0

    def test_fit_prior_returns_empty_for_degenerate_input(self):
        assert fit_prior_from_prefix(np.zeros(100)) == {}

    def test_rejects_invalid_parameters(self):
        with pytest.raises(ValueError):
            BOCPDParams(change_threshold=0.0)
        with pytest.raises(ValueError):
            BOCPDParams(predictive="unknown")
        with pytest.raises(ValueError):
            BOCPDParams(max_run_length=2)

    def test_expected_run_length_resolves_hazard(self):
        assert BOCPDParams(expected_run_length=100.0).effective_hazard == pytest.approx(0.01)

    def test_streaming_step_matches_batch_run(self):
        values = _series(np.random.default_rng(26).normal(0, 1, 200))
        params = BOCPDParams()
        batch = BOCPDDetector(params).run(values)
        detector = BOCPDDetector(params)
        detector._prior_overrides = {}
        rows = [detector.step(v) for v in values.to_numpy()]
        streamed = pd.DataFrame(rows)
        assert np.allclose(
            streamed["bocpd_change_probability"],
            batch["bocpd_change_probability"].to_numpy(),
        )


# --------------------------------------------------------------------------------------
# Confirmation engine
# --------------------------------------------------------------------------------------
def _prepared(scenario="mean_shift_up", seed=1000, n=1200, cut=600):
    """Build a real OHLCV frame whose prices follow the scenario, then prepare the inputs.

    The scenario is a series of *returns*, so it has to be integrated into a price level
    before the feature layer can turn it back into a return. Going through OHLCV rather than
    feeding the raw series to the detectors keeps the tests exercising the real path,
    including the volatility normalization that the detectors depend on.
    """
    result = make_scenario(scenario, seed=seed, n=n, cut=cut)
    returns = np.asarray(result.values, dtype="float64")
    close = pd.Series(30000.0 * np.exp(np.cumsum(returns * 0.002)))
    index = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    close.index = index
    ohlcv = pd.DataFrame(
        {
            # A distinct column from close on purpose: identical open/close trips the
            # raw-price guard, which is right but not what these tests are exercising.
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
        },
        index=index,
    )
    return prepare_inputs(ohlcv, vol_window=48)


class TestEngine:
    def _engine(self, input_name="standardized_return", **kwargs):
        overrides = {"realized_vol": {"cusum": {"center_window": 512}}}
        params = EngineParams(
            input_name=input_name, input_overrides=overrides, **kwargs
        )
        return ChangeDetectionEngine(params)

    def test_confirms_a_genuine_shift(self):
        prepared = _prepared("mean_shift_down")
        engine = self._engine("log_return_1", agreement_window_bars=48)
        results = engine.run(inputs=prepared)
        assert results["online"]["joint_change_detected"].any()

    def test_no_confirmed_events_on_stationary_data(self):
        # The single most important property: confirmation must not manufacture events when
        # nothing changes.
        for name in INPUT_NAMES:
            prepared = _prepared("stationary")
            engine = self._engine(name, agreement_window_bars=48)
            results = engine.run(inputs=prepared)
            statuses = results["online"]["change_status"].astype(int)
            assert (statuses == int(ChangeStatus.CONFIRMED_CHANGE)).sum() == 0, name

    def test_event_direction_is_not_none(self):
        # Regression: direction was read at the *anchor* bar, where CUSUM had not yet fired,
        # so both accumulators were 0 and every upward shift was labelled "none".
        prepared = _prepared("mean_shift_up")
        # The change lands at bar 600 of 1,200. `min_separation_bars` is set past the end of
        # the series so the shift's own re-detections collapse into the single event it is;
        # asserting on a frame that happens to hold one row would otherwise depend on the
        # debounce constant as much as on the direction logic under test.
        engine = self._engine(
            "log_return_1", agreement_window_bars=96, min_separation_bars=600
        )
        events = engine.events(engine.run(inputs=prepared))
        # An empty frame would pass the old `if not events.empty` guard vacuously, which is
        # how this regression shipped. Require the shift to produce an event first.
        assert not events.empty, "expected a confirmed event on a 2.5-sd upward shift"
        assert (events["direction"] == "positive").all(), events[
            ["timestamp", "direction"]
        ].to_dict("records")

    def test_downward_shift_is_labelled_negative(self):
        prepared = _prepared("mean_shift_down")
        engine = self._engine(
            "log_return_1", agreement_window_bars=96, min_separation_bars=600
        )
        events = engine.events(engine.run(inputs=prepared))
        assert not events.empty, "expected a confirmed event on a 2.5-sd downward shift"
        assert (events["direction"] == "negative").all(), events[
            ["timestamp", "direction"]
        ].to_dict("records")

    def test_confirmation_lag_is_reported_on_the_event_row(self):
        # Regression: the lag was written on the CUSUM alarm bar while the event is anchored
        # on the earlier bar, so every event row read a lag of 0.
        prepared = _prepared("mean_shift_down")
        engine = self._engine("log_return_1", agreement_window_bars=96)
        results = engine.run(inputs=prepared)
        events = engine.events(results)
        if not events.empty and "confirmation_lag_bars" in events:
            assert events["confirmation_lag_bars"].max() > 0

    def test_status_counts_are_events_not_durations(self):
        # Regression: the score stays above h for every bar of an excursion, so a level test
        # reported 456 "shocks" on 1,200 bars -- a count of duration, not of events.
        prepared = _prepared("variance_shift")
        engine = self._engine("log_return_1")
        statuses = engine.run(inputs=prepared)["online"]["change_status"].astype(int)
        shocks = (statuses == int(ChangeStatus.STATISTICAL_SHOCK)).sum()
        assert shocks < len(statuses) * 0.2

    def test_shock_requires_cusum_score(self):
        prepared = _prepared("mean_shift_up")
        engine = self._engine("standardized_return")
        online = engine.run(inputs=prepared)["online"]
        shocks = online["change_status"].astype(int) == int(ChangeStatus.STATISTICAL_SHOCK)
        assert (online.loc[shocks, "cusum_change_score"] > 5.0).all()

    def test_possible_requires_exactly_one_detector(self):
        prepared = _prepared("mean_shift_up")
        engine = self._engine("standardized_return")
        online = engine.run(inputs=prepared)["online"]
        possible = online["change_status"].astype(int) == int(ChangeStatus.POSSIBLE_CHANGE)
        either = online["cusum_detected"] | online["bocpd_detected"]
        both = online["cusum_detected"] & online["bocpd_detected"]
        assert either[possible].all()
        assert not both[possible].any()

    def test_input_override_is_applied(self):
        params = EngineParams(input_overrides={"realized_vol": {"cusum": {"center_window": 512}}})
        self.assert_center(params, 512)

    def assert_center(self, params, expected):
        resolved = params.for_input("realized_vol")
        assert resolved.cusum.center_window == expected
        assert resolved.cusum.input_name == "realized_vol"

    def test_override_absent_for_other_inputs(self):
        params = EngineParams(input_overrides={"realized_vol": {"cusum": {"center_window": 512}}})
        assert params.for_input("log_return_1").cusum.center_window is None

    def test_hmm_index_mismatch_is_refused(self):
        # Spot and futures must never be silently blended; an approximate join would
        # misalign regime labels.
        prepared = _prepared("mean_shift_up")
        engine = self._engine("log_return_1")
        hmm = pd.DataFrame(
            {"regime_key": ["BULL"] * 5},
            index=pd.date_range("2020-01-01", periods=5, freq="15min"),
        )
        with pytest.raises(ValueError, match="share no timestamps"):
            engine.run(inputs=prepared, hmm=hmm)

    def test_hmm_labels_leave_the_causal_frame_intact(self):
        # Regression: `run` unpacked `_attach_hmm`'s (online, evaluation) return value in the
        # wrong order, so the *evaluation* frame was published as `online`. Every causal
        # column -- including `change_status` -- disappeared, and `events()` then raised
        # KeyError. Unreachable unless a caller passes `hmm`, which is why this suite passed
        # while the Streamlit page, which always passes labels, was broken.
        prepared = _prepared("mean_shift_up")
        engine = self._engine("log_return_1", agreement_window_bars=96)
        hmm = pd.DataFrame(
            {"regime_key": ["BULL"] * len(prepared.frame)},
            index=prepared.frame.index,
        )
        results = engine.run(inputs=prepared, hmm=hmm)
        online = results["online"]
        assert "change_status" in online.columns
        assert "joint_change_detected" in online.columns
        assert "cusum_change_score" in online.columns
        # The split is the whole point: evaluation columns stay out of the causal frame.
        assert "hmm_transition" in results["evaluation"].columns
        assert "hmm_transition" not in online.columns
        assert not engine.events(results).empty

    def test_partial_hmm_coverage_is_accepted_and_left_missing(self):
        # A holdout prediction file covers only the tail of a long series, so it can never
        # cover the whole window. That is normal and must not be refused, but the uncovered
        # bars have to stay NA rather than being back-filled with invented regime labels.
        prepared = _prepared("mean_shift_up")
        engine = self._engine("log_return_1", agreement_window_bars=96)
        covered = prepared.frame.index[-400:]
        hmm = pd.DataFrame({"regime_key": ["BEAR"] * len(covered)}, index=covered)
        online = engine.run(inputs=prepared, hmm=hmm)["online"]
        assert int(online["hmm_regime"].notna().sum()) == len(covered)
        assert online["hmm_regime"].isna().sum() == len(prepared.frame) - len(covered)
        assert online["hmm_regime"].dropna().eq("BEAR").all()

    def test_hmm_coverage_gaps_are_not_reported_as_transitions(self):
        # A gap in label coverage would make `regime.ne(regime.shift())` fire twice at the
        # gap edges, inventing a BULL -> BEAR change the model never predicted.
        prepared = _prepared("mean_shift_up")
        engine = self._engine("log_return_1", agreement_window_bars=96)
        index = prepared.frame.index
        first, second = index[:600], index[600:]
        hmm = pd.concat(
            [
                pd.DataFrame({"regime_key": ["BULL"] * len(first)}, index=first),
                pd.DataFrame({"regime_key": ["BEAR"] * len(second)}, index=second),
            ]
        )
        # Punch a hole in the *middle* so the two labels are not adjacent.
        hmm = hmm.drop(index=index[300:400])
        evaluation = engine.run(inputs=prepared, hmm=hmm)["evaluation"]
        # Exactly one transition: BULL -> BEAR across the real boundary.
        assert int(evaluation["hmm_transition"].astype(bool).sum()) == 1
        assert evaluation["hmm_transition"].to_numpy()[600]

    def test_reconfirm_matches_a_full_run_at_every_window(self):
        """The confirmation-only path must be indistinguishable from a full run.

        `reconfirm` exists because a full engine run over the 247k-bar series takes about two
        minutes, which makes searching the agreement window infeasible. If it drifted from
        `run` in any way, every selected window would be scored under different rules from
        the ones it was selected for, and the out-of-sample number would describe a detector
        that was never actually run.
        """
        prepared = _prepared("mean_shift_up")
        detector_params = dict(cusum=CUSUMParams(h=5.0, k=1.25),
                               bocpd=BOCPDParams(change_threshold=0.05))
        engine = self._engine("log_return_1", **detector_params)
        online = engine.run(inputs=prepared)["online"]

        confirmed = []
        for window in (0, 1, 8, 32, 96, 400):
            quick = engine.reconfirm(online, agreement_window_bars=window)
            full = ChangeDetectionEngine(
                EngineParams(input_name="log_return_1", agreement_window_bars=window,
                             **detector_params)
            ).run(inputs=prepared)["online"]
            for column in ("joint_change_detected", "change_status", "change_direction",
                           "confirmation_lag_bars", "change_status_label"):
                pd.testing.assert_series_equal(
                    quick[column], full[column], obj=f"window={window} {column}"
                )
            confirmed.append(int(quick["joint_change_detected"].sum()))

        # Monotone: a wider window can only pair more alarms, never fewer.
        assert confirmed == sorted(confirmed)
        assert confirmed[0] == 0
        assert confirmed[-1] > confirmed[0]

    def test_reconfirm_leaves_raw_detector_columns_untouched(self):
        prepared = _prepared("variance_shift")
        engine = self._engine("log_return_1", agreement_window_bars=8)
        online = engine.run(inputs=prepared)["online"]
        quick = engine.reconfirm(online, agreement_window_bars=96)
        for column in ("cusum_change_score", "bocpd_change_probability", "cusum_positive",
                       "cusum_negative", "bocpd_run_length_map", "input_value",
                       "cusum_detected", "bocpd_detected"):
            pd.testing.assert_series_equal(quick[column], online[column], obj=column)

    def test_reconfirm_rejects_a_frame_it_cannot_confirm(self):
        prepared = _prepared("mean_shift_up")
        engine = self._engine("log_return_1")
        with pytest.raises(KeyError, match="cusum_detected"):
            engine.reconfirm(prepared.frame, agreement_window_bars=8)

    def test_regimes_are_the_existing_four(self):
        assert HMM_REGIMES == ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL")
        assert "HIGH_VOL" not in HMM_REGIMES

    def test_transition_matching_is_evaluation_only(self):
        prepared = _prepared("mean_shift_up")
        engine = self._engine("log_return_1", agreement_window_bars=96)
        results = engine.run(inputs=prepared)
        assert results["evaluation"].empty
        assert "hmm_transition" not in results["online"].columns

    def test_missing_input_raises(self):
        # A detector that silently fills a missing input with zeros reports "nothing
        # changed" instead of "I had no data". Silent zero-fill is how a broken feature
        # pipeline presents as a clean bill of health.
        prepared = _prepared("mean_shift_up")
        stripped = DetectorInputs(
            frame=prepared.frame.drop(columns=["standardized_return"]),
            ready=prepared.ready,
            params=prepared.params,
        )
        engine = self._engine("standardized_return")
        with pytest.raises(KeyError):
            engine.run(inputs=stripped)


# --------------------------------------------------------------------------------------
# Synthetic benchmark
# --------------------------------------------------------------------------------------
class TestSynthetic:
    def test_trading_note_is_the_exact_required_sentence(self):
        assert TRADING_NOTE == "NOT MEASURED \u2014 this project has no trading layer."

    def test_no_trading_metrics_are_produced(self):
        scored = score_detections([200], [200], 400)
        for forbidden in ("pnl", "sharpe", "return_over_trades", "profit"):
            assert not any(forbidden in key.lower() for key in scored.as_row())

    def test_stationary_scenario_has_no_change_points(self):
        assert make_scenario("stationary", seed=1, n=500, cut=250).change_points == ()

    def test_scenarios_plant_their_change_points(self):
        for name in ("mean_shift_up", "mean_shift_down", "variance_shift"):
            scenario = make_scenario(name, seed=1, n=600, cut=300)
            assert 300 in scenario.change_points

    def test_upward_and_downward_scenarios_differ(self):
        up = make_scenario("mean_shift_up", seed=1, n=600, cut=300).values
        down = make_scenario("mean_shift_down", seed=1, n=600, cut=300).values
        assert up[400:].mean() > up[:250].mean()
        assert down[400:].mean() < down[:250].mean()

    def test_seed_makes_scenarios_reproducible(self):
        first = make_scenario("mean_shift_up", seed=42, n=400, cut=200).values
        second = make_scenario("mean_shift_up", seed=42, n=400, cut=200).values
        assert np.allclose(first, second)

    def test_scenario_registry_covers_the_expected_cases(self):
        assert {"stationary", "mean_shift_up", "mean_shift_down", "variance_shift"} <= set(SCENARIOS)

    def test_detectors_detect_a_planted_shift(self):
        prepared = _prepared("mean_shift_up")
        series = prepared.frame["standardized_return"].dropna()
        cusum = CUSUMDetector(CUSUMParams(k=0.5)).run(series)["change_detected"].to_numpy()
        bocpd = (
            BOCPDDetector(BOCPDParams())
            .run(series)["change_detected"]
            .to_numpy()
        )
        assert cusum[600:].any() or bocpd[600:].any()

    def test_score_is_zero_when_nothing_is_detected(self):
        scored = score_detections([], [300], 400)
        assert scored.recall == 0.0
        assert scored.detected == 0

    def test_exact_hit_scores_perfectly(self):
        scored = score_detections([300], [300], 400)
        assert scored.precision == 1.0
        assert scored.recall == 1.0
        assert scored.f1 == 1.0
        assert scored.median_delay_bars == 0.0

    def test_evaluate_from_excludes_earlier_detections(self):
        # Without this the held-out evaluation would credit detections made on the
        # development split, which is a leak that flatters every detector.
        scored = score_detections([100, 700], [700], 1000, evaluate_from=500)
        assert scored.detected == 1
        assert scored.recall == 1.0

    def test_evaluate_forwards_the_held_out_boundary(self):
        """`_evaluate` must actually apply the boundary it is handed.

        Regression: `score_detections` has always honoured `evaluate_from` and its docstring
        explains the leak it prevents, but `_evaluate` accepted the argument and never passed
        it on. Every "held out" score was therefore computed over the entire series, while the
        output rows still recorded an `evaluate_from` that had never been applied -- so the
        report claimed a split it was not performing.
        """
        from src.change_detection.synthetic import _evaluate

        rng = np.random.default_rng(7)
        values = rng.normal(0.0, 1.0, 800)
        change = (400,)

        whole_series = _evaluate(values, change, "standardized_return", 5.0, 0.05)
        held_out = _evaluate(
            values, change, "standardized_return", 5.0, 0.05, evaluate_from=400
        )
        for detector in whole_series:
            assert (
                held_out[detector].detected <= whole_series[detector].detected
            ), detector
        # The boundary is a suffix filter, so a series whose only detections sit before it
        # must score nothing in the held-out region.
        if whole_series["cusum"].detected:
            assert held_out["cusum"].detected < whole_series["cusum"].detected

    def test_benchmark_records_the_boundary_it_uses(self):
        # The metadata has to name the same bar the rows were scored from. It previously said
        # `int(n_bars * development_fraction)` = 1,200 while the rows said 1,000.
        from src.change_detection.synthetic import run_benchmark

        result = run_benchmark(
            inputs=("standardized_return",), seeds=1, n_bars=1200, cut=600,
            development_fraction=0.5,
        )
        assert result.metadata["evaluate_from_bar"] == 300
        assert result.metadata["development_cut_bar"] == 300
        # The aggregate has to carry the boundary too, or the written CSV says nothing about
        # which bars it scored.
        assert "evaluate_from_bar" in result.summary.columns
        assert set(result.summary["evaluate_from_bar"]) == {300}
        assert set(result.summary["split"]) == {"held_out"}
        # The planted change must sit inside the scored region, otherwise the held-out score
        # is scoring a detector for missing an event it was never allowed to see.
        assert 600 > result.metadata["evaluate_from_bar"]

    def test_staged_search_finds_what_an_exhaustive_search_finds(self, monkeypatch):
        """Coordinate descent must not quietly walk past the grid's optimum.

        The staged search exists only because the exhaustive grid is 81 full detector runs and
        the staged one is 15. That is a deal only if the two agree. The earlier version took
        each stage's `max` over *every* candidate evaluated so far, which let a later stage
        re-pick an earlier coordinate -- no longer descent, and the evaluation count in the
        docstring was wrong too.
        """
        from src.change_detection import synthetic as synth

        # A 2x2x2x2 grid keeps the comparison to a handful of runs. `n_bars` must clear the
        # 256-bar warmup before the planted change, or every candidate scores F1 = 0 and the
        # comparison is vacuous.
        monkeypatch.setattr(
            synth, "_candidate_grid",
            lambda windows: {
                "cusum_h": [3.0, 5.0],
                "cusum_k": [0.5, 1.25],
                "bocpd_threshold": [0.05, 0.20],
                "agreement_window_bars": [2, 8],
            },
        )
        kwargs = dict(
            inputs="log_return_1",
            scenarios=("mean_shift_up", "mean_shift_down"),
            seeds=1,
            n_bars=900,
            cut=800,
            development_fraction=0.6,
            initial_cusum_h=5.0,
            initial_cusum_k=1.25,
            initial_bocpd_threshold=0.05,
        )

        staged = synth._select_parameters(staged=True, **kwargs)
        exhaustive = synth._select_parameters(staged=False, **kwargs)

        # Coordinate descent may land on a different *tied* optimum than the full grid, so
        # parameter equality is not the invariant. The invariant is that walking the grid in
        # stages never returns something worse than walking all of it.
        assert staged["development_mean_joint_f1"] >= exhaustive["development_mean_joint_f1"]
        if staged["development_mean_joint_f1"] > exhaustive["development_mean_joint_f1"]:
            pytest.fail(
                "staged search beat the exhaustive grid, which means it evaluated a "
                "combination the exhaustive search never considered -- the two are not "
                "searching the same space"
            )
        for field in ("cusum_h", "cusum_k", "bocpd_threshold", "agreement_window_bars"):
            if staged["development_mean_joint_f1"] == exhaustive["development_mean_joint_f1"]:
                break
            assert staged[field] == exhaustive[field], field
        # Guard against the comparison passing because nothing was detectable at all.
        assert staged["development_mean_joint_f1"] > 0.0

# --------------------------------------------------------------------------------------
# Timeline analysis layer (presets, events, comparison, summary, artifacts)
# --------------------------------------------------------------------------------------
class TestTimelineAnalysis:
    """The pure-logic layer behind the Timeline forensic workspace."""

    def test_presets_match_the_workspace_spec(self):
        from src.change_detection.analysis import CUSUM_PRESETS

        assert CUSUM_PRESETS["STRICT"] == {
            "k": 1.25, "h": 5.0, "cooldown_bars": 12, "reset_factor": 0.0,
        }
        assert CUSUM_PRESETS["MEDIUM"] == {
            "k": 0.75, "h": 4.0, "cooldown_bars": 6, "reset_factor": 0.5,
        }
        assert CUSUM_PRESETS["SENSITIVE"] == {
            "k": 0.50, "h": 3.0, "cooldown_bars": 4, "reset_factor": 0.5,
        }

    def test_resolve_preset_named_values_ignore_the_sliders(self):
        from src.change_detection.analysis import resolve_cusum_preset

        session = {"k": 9.9, "h": 99.0, "cooldown_bars": 999, "reset_factor": 1.0}
        strict = resolve_cusum_preset("STRICT", session)
        assert strict == {"k": 1.25, "h": 5.0, "cooldown_bars": 12, "reset_factor": 0.0}
        custom = resolve_cusum_preset("CUSTOM", session)
        assert custom == {k: float(v) for k, v in session.items()}

    def test_resolve_preset_rejects_unknown_names_and_incomplete_custom(self):
        from src.change_detection.analysis import resolve_cusum_preset

        with pytest.raises(KeyError):
            resolve_cusum_preset("AGGRESSIVE", {})
        with pytest.raises(ValueError):
            resolve_cusum_preset("CUSTOM", {"k": 1.0, "h": 5.0})

    def test_marker_shapes_are_triangle_circle_star(self):
        from src.change_detection.analysis import MARKER_SHAPES

        assert MARKER_SHAPES == {"CUSUM": "triangle", "BOCPD": "circle", "HMM": "star"}

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def _online(cusum_at=(), bocpd_at=(), n=200, cusum_direction="positive"):
        index = pd.date_range("2024-01-01", periods=n, freq="15min")
        frame = pd.DataFrame(
            {
                "cusum_detected": False,
                "bocpd_detected": False,
                "cusum_change_score": 0.0,
                "bocpd_change_probability": 0.01,
                "change_direction": "none",
            },
            index=index,
        )
        for b in cusum_at:
            frame.iloc[b, frame.columns.get_loc("cusum_detected")] = True
            frame.iloc[b, frame.columns.get_loc("cusum_change_score")] = 6.5
            frame.iloc[b, frame.columns.get_loc("change_direction")] = cusum_direction
        for b in bocpd_at:
            frame.iloc[b, frame.columns.get_loc("bocpd_detected")] = True
            frame.iloc[b, frame.columns.get_loc("bocpd_change_probability")] = 0.42
        return frame

    @classmethod
    def _pair(cls, cusum_at, bocpd_at, **kwargs):
        from src.change_detection.analysis import extract_events, match_events

        online = cls._online(cusum_at, bocpd_at)
        cus = extract_events(online, detector="cusum", min_separation_bars=1)
        boc = extract_events(online, detector="bocpd", min_separation_bars=1)
        return cus, boc, match_events(cus, boc, **kwargs)

    def test_extract_events_debounces_to_one_row_per_cluster(self):
        from src.change_detection.analysis import extract_events

        online = self._online(cusum_at=[10, 11, 12, 50])
        events = extract_events(online, detector="cusum", min_separation_bars=12)
        assert list(events["bar_index"]) == [10, 50]
        # Debounce keeps the first alarm of the cluster, with its reading.
        assert float(events["score"].iloc[0]) == pytest.approx(6.5)
        assert str(events["direction"].iloc[0]) == "positive"

    def test_pair_within_window_is_confirmed_by_both(self):
        from src.change_detection.analysis import (
            DEFAULT_MATCHING_WINDOW_BARS,
            LABEL_CONFIRMED_BY_BOTH,
        )

        cus, boc, comparison = self._pair([10], [12])
        assert DEFAULT_MATCHING_WINDOW_BARS == 8
        assert len(comparison) == 1
        row = comparison.iloc[0]
        assert row["classification"] == LABEL_CONFIRMED_BY_BOTH
        assert row["lag_bars"] == 2
        # Anchor is the earlier of the pair (bar 10), where evidence started.
        assert pd.Timestamp(row["anchor"]) == cus["timestamp"].iloc[0]

    def test_unpaired_events_are_cusum_only_and_bocpd_only(self):
        from src.change_detection.analysis import (
            LABEL_BOCPD_ONLY,
            LABEL_CUSUM_ONLY,
        )

        cus, boc, comparison = self._pair([10, 50], [90])
        got = sorted(comparison["classification"].tolist())
        assert got == sorted([LABEL_CUSUM_ONLY, LABEL_CUSUM_ONLY, LABEL_BOCPD_ONLY])

    def test_pairs_outside_the_window_stay_unmatched(self):
        from src.change_detection.analysis import (
            LABEL_BOCPD_ONLY,
            LABEL_CUSUM_ONLY,
        )

        _, _, comparison = self._pair([10], [30])  # 20 bars apart, window is 8
        assert sorted(comparison["classification"].tolist()) == sorted(
            [LABEL_CUSUM_ONLY, LABEL_BOCPD_ONLY]
        )

    def test_directionless_pair_is_a_near_match(self):
        from src.change_detection.analysis import LABEL_NEAR_MATCH

        index = pd.date_range("2024-01-01", periods=100, freq="15min")
        online = self._online(cusum_at=[10], bocpd_at=[11])
        # The engine can corroborate no direction; that downgrades CONFIRMED to NEAR.
        online.loc[index[10], "change_direction"] = "none"
        from src.change_detection.analysis import extract_events, match_events

        cus = extract_events(online, detector="cusum", min_separation_bars=1)
        boc = extract_events(online, detector="bocpd", min_separation_bars=1)
        comparison = match_events(cus, boc, require_direction_agreement=True)
        assert comparison["classification"].tolist() == [LABEL_NEAR_MATCH]
        # With the requirement off the same pair counts as confirmed.
        relaxed = match_events(cus, boc, require_direction_agreement=False)
        assert relaxed["classification"].tolist() == ["CONFIRMED_BY_BOTH"]

    def test_each_event_pairs_at_most_once(self):
        from src.change_detection.analysis import LABEL_CUSUM_ONLY, LABEL_CONFIRMED_BY_BOTH

        # Two CUSUM alarms flanking one BOCPD alarm: the first CUSUM claims it, the
        # second must stay unpaired rather than double-using the same corroboration.
        _, _, comparison = self._pair([10, 12], [11])
        assert len(comparison) == 2
        assert sorted(comparison["classification"].tolist()) == sorted(
            [LABEL_CONFIRMED_BY_BOTH, LABEL_CUSUM_ONLY]
        )
        confirmed = comparison[comparison["classification"] == LABEL_CONFIRMED_BY_BOTH]
        assert int(confirmed["lag_bars"].iloc[0]) == 1

    def test_summary_cards_agreement_rate_and_median_diff(self):
        from src.change_detection.analysis import summary_cards

        cus, boc, comparison = self._pair([10, 50], [12, 90])
        # Pair (10,12) has lag 2; events at 50 and 90 are unpaired.
        cards = summary_cards(cus, boc, comparison)
        assert cards["cusum_events"] == 2
        assert cards["bocpd_events"] == 2
        assert cards["confirmed_by_both"] == 1
        assert cards["cusum_only"] == 1
        assert cards["bocpd_only"] == 1
        assert cards["agreement_rate"] == pytest.approx(1 / 2)
        assert cards["median_detection_diff_bars"] == pytest.approx(2.0)

    def test_summary_agreement_is_zero_when_neither_fired(self):
        from src.change_detection.analysis import summary_cards

        online = self._online()
        from src.change_detection.analysis import extract_events, match_events

        empty_cus = extract_events(online, detector="cusum")
        empty_boc = extract_events(online, detector="bocpd")
        cards = summary_cards(empty_cus, empty_boc, match_events(empty_cus, empty_boc))
        assert cards["agreement_rate"] == 0.0
        assert cards["cusum_events"] == 0

    def test_classify_timeline_labels_every_bar(self):
        from src.change_detection.analysis import (
            LABEL_BOCPD_ONLY,
            LABEL_CONFIRMED_BY_BOTH,
            LABEL_CUSUM_ONLY,
            LABEL_NO_MATCH,
            CLASSIFICATION_LABELS,
            classify_timeline,
        )

        index = pd.date_range("2024-01-01", periods=200, freq="15min")
        cus, boc, comparison = self._pair([10], [12])
        labels = classify_timeline(index, comparison, event_bars={"CUSUM": [50], "BOCPD": [90]})
        assert labels.loc[index[10]] == LABEL_CONFIRMED_BY_BOTH
        assert labels.loc[index[50]] == LABEL_CUSUM_ONLY
        assert labels.loc[index[90]] == LABEL_BOCPD_ONLY
        assert labels.loc[index[11]] == LABEL_NO_MATCH
        # Every bar carries exactly one of the five labels; counts sum to the window.
        assert set(labels.unique()) <= set(CLASSIFICATION_LABELS)
        assert len(labels) == 200

    # -- artifacts -------------------------------------------------------------
    def test_artifact_dirname_comes_from_the_candle_not_the_clock(self):
        from src.change_detection.analysis import artifact_dir_name

        name = artifact_dir_name(pd.Timestamp("2025-02-20 15:45:00", tz="UTC"))
        assert name == "timeline_change_detection_20250220_154500"
        # Same candle -> same directory, whatever day it is run on.
        assert artifact_dir_name(pd.Timestamp("2025-02-20 15:45:00", tz="UTC")) == name

    def test_write_artifacts_writes_exactly_five_files_and_keeps_config_read_only(
        self, tmp_path
    ):
        from src.change_detection.analysis import (
            artifact_dir_name,
            summary_cards,
            write_timeline_artifacts,
        )

        config_path = (
            __import__("pathlib").Path(__file__).resolve().parents[1]
            / "config" / "default.yaml"
        )
        config_before = config_path.read_bytes()

        anchor = pd.Timestamp("2025-02-20 15:45:00", tz="UTC")
        cus, boc, comparison = self._pair([10, 50], [12, 90])
        cards = summary_cards(cus, boc, comparison)
        target = write_timeline_artifacts(
            tmp_path,
            anchor=anchor,
            config={"preset": "STRICT", "matching_window_bars": 8, "anchor": anchor},
            cusum_events=cus,
            bocpd_events=boc,
            comparison=comparison,
            summary=cards,
        )
        assert target == tmp_path / artifact_dir_name(anchor)
        assert {p.name for p in target.iterdir()} == {
            "config.json", "cusum_events.csv", "bocpd_events.csv",
            "comparison.csv", "summary.json",
        }
        import json

        saved = json.loads((target / "config.json").read_text(encoding="utf-8"))
        assert saved["preset"] == "STRICT"
        assert saved["anchor"] == "2025-02-20T15:45:00+00:00"
        # Session overrides are saved into the artifact directory only; the source config
        # file must be byte-identical afterwards.
        assert config_path.read_bytes() == config_before

    def test_written_artifacts_are_reproducible(self, tmp_path):
        from src.change_detection.analysis import write_timeline_artifacts

        anchor = pd.Timestamp("2024-06-01 00:00:00", tz="UTC")
        cus, boc, comparison = self._pair([10], [12])
        kwargs = dict(
            anchor=anchor,
            config={"preset": "MEDIUM"},
            cusum_events=cus,
            bocpd_events=boc,
            comparison=comparison,
            summary={"agreement_rate": 1.0},
        )
        first = write_timeline_artifacts(tmp_path / "a", **kwargs)
        second = write_timeline_artifacts(tmp_path / "b", **kwargs)
        assert first.name == second.name
        for name in ("config.json", "comparison.csv", "cusum_events.csv"):
            assert (first / name).read_bytes() == (second / name).read_bytes()
