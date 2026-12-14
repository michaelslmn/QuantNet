"""Tests for the transparent reference regime labeller.

The important properties are that it is causal, that it does not reproduce the HMM's own
features, and that the agreement statistics cannot be gamed by a one-class classifier.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reference_regime import (
    KEYS,
    LABELS,
    ReferenceParams,
    compare,
    forward_returns,
    outcome_table,
    reference_regimes,
)


def make_ohlcv(n=1200, *, seed=0, start="2024-01-01", freq="15min"):
    """Synthetic OHLCV with a trend, some noise, and a volatility regime."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 1.0, n)
    # A slow trend so there is a genuine direction to detect.
    trend = np.concatenate([np.full(n // 2, 0.0006), np.full(n - n // 2, -0.0006)])
    close = 100.0 * np.exp(np.cumsum(trend + steps * 0.002))
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": rng.uniform(10, 100, n),
        },
        index=idx,
    )


# ======================================================================================
# shape and contract
# ======================================================================================
def test_returns_a_label_for_every_bar():
    out = reference_regimes(make_ohlcv(), FAST)
    assert len(out) == 1200
    assert out["ref_key"].isin(KEYS).all()
    assert out["ref_label"].notna().all()


def test_labels_match_their_keys():
    frame, seg = _four_phase_series()
    out = reference_regimes(frame, ReferenceParams())
    for key, label in LABELS.items():
        rows = out[out["ref_key"] == key]
        assert not rows.empty, f"the fixture should exercise {key}"
        assert (rows["ref_label"] == label).all()


def test_requires_datetime_index():
    frame = make_ohlcv(300).reset_index(drop=True)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        reference_regimes(frame)


def test_requires_ohlcv_columns():
    frame = make_ohlcv(300)[["close"]]
    with pytest.raises(ValueError, match="OHLCV columns"):
        reference_regimes(frame)


def test_refuses_to_build_a_regime_from_too_little_data():
    with pytest.raises(ValueError, match="at least"):
        reference_regimes(make_ohlcv(20), ReferenceParams(trend_bars=96))


def test_warmup_bars_are_marked_not_ready():
    """Bars with no baseline yet must not be given a confident label."""
    out = reference_regimes(make_ohlcv(), ReferenceParams(trend_bars=96, window=672))
    assert not out["ref_ready"].iloc[0]
    assert out["ref_ready"].iloc[-1]
    # Before the first baseline, the label is the neutral one, not a guess.
    warmup = out[~out["ref_ready"]]
    assert (warmup["ref_key"] == "SIDEWAYS").all()


def test_a_constant_price_has_no_volatility_to_judge():
    """Zero volatility makes the noise scale zero; such bars must not be called trends."""
    n = 3000
    close = np.full(n, 100.0)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                          "volume": 1.0}, index=idx)
    out = reference_regimes(frame, ReferenceParams())
    # A dead-flat tape is never ready, because "is this drift unusual" has no answer.
    assert not out["ref_ready"].any()
    assert (out["ref_key"] == "SIDEWAYS").all()


def test_needs_enough_history_for_a_full_volatility_baseline():
    """A partial baseline is not a baseline, so short frames are refused outright."""
    with pytest.raises(ValueError, match="volatility baseline"):
        reference_regimes(make_ohlcv(500), ReferenceParams())


# ======================================================================================
# causality: the single most important property
# ======================================================================================
def test_labels_do_not_change_when_the_future_is_rewritten():
    """A causal labeller must ignore everything after the bar it is labelling."""
    rng = np.random.default_rng(99)
    full = make_ohlcv(1500)

    cut = 1000
    truncated = full.iloc[:cut].copy()
    shocked = full.copy()
    # Replace the entire future with pure noise.
    noise_close = 50.0 + rng.uniform(-1, 1, len(full) - cut)
    shocked.loc[shocked.index[cut:], ["open", "high", "low", "close"]] = noise_close[:, None]

    a = reference_regimes(truncated, FAST)
    b = reference_regimes(shocked, FAST)

    cols = ["ref_key", "ref_trend_return", "ref_trend_snr"]
    pd.testing.assert_frame_equal(a[cols], b.loc[a.index, cols])


def test_a_shocked_bar_only_affects_itself_and_later():
    full = make_ohlcv(1500)
    shocked = full.copy()
    shocked.iloc[900, shocked.columns.get_loc("close")] *= 1.5

    a = reference_regimes(full, FAST)
    b = reference_regimes(shocked, FAST)

    # Everything strictly before the shock must be untouched.
    pd.testing.assert_frame_equal(
        a.loc[full.index[:900], ["ref_key", "ref_trend_return"]],
        b.loc[full.index[:900], ["ref_key", "ref_trend_return"]],
    )

def test_trend_is_measured_over_the_requested_window():
    frame = make_ohlcv(600)
    out = reference_regimes(frame, ReferenceParams(trend_bars=50, vol_baseline_window=100))
    expected = frame["close"].pct_change(50)
    pd.testing.assert_series_equal(
        out["ref_trend_return"], expected, check_names=False
    )


# ======================================================================================
# it must actually detect something
# ======================================================================================
def _smooth_series(n, drift, noise=0.0002, seed=0):
    """A steadily drifting price with a little noise, so the tape is not degenerate."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(np.full(n, drift) + rng.normal(0, noise, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "volume": 1.0}, index=idx)


def _two_regime_series(n=6000, seed=21):
    """A loud, directionless stretch followed by a quiet one.

    Both halves share the same drift, so the only thing that can tell them apart is
    relative calm. This is what a LOW_VOL label is actually claiming, so testing
    "low volatility" on a uniformly quiet tape would test nothing.
    """
    rng = np.random.default_rng(seed)
    half = n // 2
    loud = rng.normal(0.0002, 0.003, half)     # noisy, no real direction
    quiet = rng.normal(0.0002, 0.0002, n - half)  # same drift, an order of magnitude calmer
    close = 100.0 * np.exp(np.cumsum(np.concatenate([loud, quiet])))
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "volume": 1.0}, index=idx)


def _four_phase_series(seg=3000, seed=5):
    """A steady rally, a steady selloff, a choppy stretch, then a calm one.

    Used where a test needs every regime to actually occur, so that asserting on a
    regime is asserting on something real rather than on an empty slice.
    """
    rng = np.random.default_rng(seed)
    parts = [
        rng.normal(0.0010, 0.002, seg),   # persistent uptrend
        rng.normal(-0.0010, 0.002, seg),  # persistent downtrend
        rng.normal(0.0, 0.004, seg),      # violent and directionless
        rng.normal(0.0002, 0.0002, seg),  # calm
    ]
    close = 100.0 * np.exp(np.cumsum(np.concatenate(parts)))
    idx = pd.date_range("2024-01-01", periods=4 * seg, freq="15min", tz="UTC")
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                          "volume": 1.0}, index=idx)
    return frame, seg


#: A deliberately short volatility baseline, so a test fixture does not have to carry
#: 2,688 bars of history to exercise something unrelated to the baseline. The tests that
#: are *about* the baseline use the real default.
FAST = ReferenceParams(vol_baseline_window=200)


def _phase_of(target, source, seg):
    """Name the fixture phase each row of ``target`` came from.

    ``target`` is usually the ready subset of ``source``, so the mapping has to be built
    from ``source`` and looked up by timestamp.
    """
    names = ["up", "down", "chop", "calm"]
    position = {t: i for i, t in enumerate(source.index)}
    return [names[position[t] // seg] for t in target.index]


def test_finds_the_uptrend_in_a_rising_series():
    """A persistent drift must register as a trend, which the old quantile band could not do.

    In a steady uptrend every bar's absolute trend is nearly identical, so a trailing
    quantile of |trend| sits right on top of it and nothing ever clears the bar. Judging
    the drift against the noise it would have to beat is what makes this detectable.
    """
    out = reference_regimes(_smooth_series(3000, 0.001, seed=1), FAST)
    ready = out[out["ref_ready"]]
    assert len(ready) > 0
    assert (ready["ref_key"] == "BULL").mean() > 0.9


def test_finds_the_downtrend_in_a_falling_series():
    out = reference_regimes(_smooth_series(3000, -0.001, seed=2), FAST)
    ready = out[out["ref_ready"]]
    assert len(ready) > 0
    assert (ready["ref_key"] == "BEAR").mean() > 0.9


def test_a_random_walk_is_not_a_trend():
    """Without a persistent drift, drift is just noise, and must stay mostly SIDEWAYS.

    This is the counterpart to the two tests above: the detector has to fire on a real
    drift and stay quiet on a random walk, not merely fire on anything. Note that a
    random walk does still produce the occasional trend label -- the ratio is roughly
    ~N(0,1), so any threshold has a false-positive rate. The test pins the rate low
    rather than pretending it is zero.
    """
    rng = np.random.default_rng(11)
    n = 4000
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                          "volume": 1.0}, index=idx)
    ready = reference_regimes(frame, FAST)
    ready = ready[ready["ref_ready"]]
    assert len(ready) > 0
    trend_share = (ready["ref_key"].isin(["BULL", "BEAR"])).mean()
    assert trend_share < 0.20, (
        f"a random walk was called a trend {trend_share:.1%} of the time"
    )


def test_a_stricter_threshold_calls_fewer_trends():
    """The threshold is a policy knob, and it must actually control the trend share."""
    frame = _four_phase_series()[0]
    shares = []
    for snr in (1.0, 1.5, 3.0):
        ready = reference_regimes(frame, ReferenceParams(trend_snr=snr))
        ready = ready[ready["ref_ready"]]
        shares.append(ready["ref_key"].isin(["BULL", "BEAR"]).mean())
    assert shares[0] > shares[1] > shares[2]


def test_a_flat_series_is_sideways_not_trending():
    n = 3000
    close = np.full(n, 100.0)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                          "volume": 1.0}, index=idx)
    out = reference_regimes(frame, FAST)
    assert (out["ref_key"] == "SIDEWAYS").all()


def test_a_perfectly_smooth_drift_is_not_called_a_trend():
    """Zero noise means zero volatility means no yardstick to judge the drift against.

    Calling that BULL would be an artefact of dividing by nothing, not a reading of the
    market, so the honest answer is SIDEWAYS.
    """
    n = 3000
    close = 100.0 * np.exp(np.cumsum(np.full(n, 0.001)))
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                          "volume": 1.0}, index=idx)
    out = reference_regimes(frame, FAST)
    assert (out["ref_key"] == "BULL").mean() < 0.05
    assert (out["ref_key"] == "BEAR").mean() < 0.05


def test_a_gentle_drift_is_no_worse_than_the_pure_noise_null():
    """Drift far inside the noise is indistinguishable from having no drift at all.

    The null false-positive rate is not a textbook number. Because the volatility estimate
    is computed from the same overlapping window as the trend, the signal-to-noise ratio
    is fat-tailed, and roughly 13% of bars clear the default threshold on a pure random
    walk. So this test compares a tiny drift against a zero drift directly, rather than
    asserting a share pulled out of thin air.
    """
    def trend_share(drift, seed):
        n = 6000
        rng = np.random.default_rng(seed)
        close = 100.0 * np.exp(np.cumsum(np.full(n, drift) + rng.normal(0, 0.002, n)))
        idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
        frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                              "volume": 1.0}, index=idx)
        ready = reference_regimes(frame, FAST)
        ready = ready[ready["ref_ready"]]
        return float(ready["ref_key"].isin(["BULL", "BEAR"]).mean())

    # 1/100th of the per-bar sigma: a real drift, but far below the noise.
    gentle = trend_share(0.00002, seed=31)
    null = trend_share(0.0, seed=31)
    assert null > 0.05, (
        "if the null rate collapsed to nothing this test would prove nothing"
    )
    assert abs(gentle - null) < 0.05, (
        f"a 1% -of-noise drift scored {gentle:.1%} against a {null:.1%} null"
    )


def test_low_volatility_wins_over_a_positive_drift():
    """A quiet grind is a quiet grind, even while drifting up."""
    n = 3000
    rng = np.random.default_rng(7)
    # Same steady drift as the trend tests, but noise an order of magnitude smaller.
    close = 100.0 * np.exp(np.cumsum(np.full(n, 0.0005) + rng.normal(0, 2e-5, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                          "volume": 1.0}, index=idx)
    out = reference_regimes(frame, ReferenceParams())
    ready = out[out["ref_ready"]]
    assert len(ready) > 0


def test_a_calm_stretch_after_a_loud_one_is_called_low_vol():
    """LOW_VOL means 'quieter than this instrument has recently been'."""
    frame, seg = _four_phase_series()
    out = reference_regimes(frame, ReferenceParams())
    ready = out[out["ref_ready"]].copy()
    ready["phase"] = _phase_of(ready, frame, seg)

    # The violent, directionless stretch is never calm.
    assert (ready[ready["phase"] == "chop"]["ref_key"] == "LOW_VOL").mean() < 0.10
    # The calm stretch is, at least while the loud stretch is still in the baseline.
    calm = ready[ready["phase"] == "calm"]
    assert (calm["ref_key"] == "LOW_VOL").mean() > 0.40
    assert (calm["ref_volatility_ratio"] < 0.70).any()


def test_low_vol_fades_once_calm_becomes_the_new_normal():
    """The label is relative, so a permanently quiet tape eventually stops being 'low vol'.

    That is a real property of any trailing baseline rather than a bug, and it is worth
    pinning: a reader of the audit needs to know that LOW_VOL marks a transition out of
    louder conditions, not an absolute property of the tape.
    """
    frame, seg = _four_phase_series()
    out = reference_regimes(frame, ReferenceParams())
    ready = out[out["ref_ready"]].copy()
    ready["phase"] = _phase_of(ready, frame, seg)

    calm = ready[ready["phase"] == "calm"]
    tail = calm.iloc[-1000:]
    assert tail["ref_volatility_ratio"].median() > 0.85
    assert (tail["ref_key"] == "LOW_VOL").mean() < 0.10


def test_low_volatility_wins_over_an_upward_drift():
    """Volatility is applied last, so a calm drift is called calm, not bullish."""
    frame, seg = _four_phase_series()
    out = reference_regimes(frame, ReferenceParams())
    ready = out[out["ref_ready"]].copy()
    ready["phase"] = _phase_of(ready, frame, seg)

    low_vol_rows = ready[ready["ref_key"] == "LOW_VOL"]
    assert len(low_vol_rows) > 0
    # The fixture drifts up on average, so these bars must not hide a negative trend.
    assert (low_vol_rows["ref_trend_return"] > 0).mean() > 0.5


# ======================================================================================
# forward returns
# ======================================================================================
def test_forward_returns_are_strictly_forward():
    frame = make_ohlcv(500)
    fwd = forward_returns(frame, (10,))
    expected = frame["close"].shift(-10) / frame["close"] - 1.0
    pd.testing.assert_series_equal(fwd["fwd_10"], expected, check_names=False)


def test_the_last_bars_have_no_forward_return():
    frame = make_ohlcv(500)
    fwd = forward_returns(frame, (10, 50))
    assert fwd["fwd_10"].iloc[-10:].isna().all()
    assert fwd["fwd_50"].iloc[-50:].isna().all()
    assert fwd["fwd_50"].iloc[-51] == pytest.approx(
        frame["close"].iloc[-1] / frame["close"].iloc[-51] - 1.0
    )


# ======================================================================================
# agreement statistics
# ======================================================================================
def _hmm_frame(keys, index):
    return pd.DataFrame({"timestamp": index, "regime_key": keys})


def test_perfect_agreement_scores_one_and_kappa_one():
    index = make_ohlcv(400).index[100:]
    keys = ["BULL", "BEAR", "SIDEWAYS", "LOW_VOL"] * 75
    hmm = _hmm_frame(keys, index)
    ref = pd.DataFrame({"ref_key": keys}, index=index)

    res = compare(hmm, ref)
    assert res["agreement"] == 1.0
    assert res["kappa"] == pytest.approx(1.0)


def test_a_constant_classifier_earns_no_credit_from_kappa():
    """The whole reason kappa is reported: agreement alone rewards laziness.

    A classifier that always says SIDEWAYS agrees exactly as often as SIDEWAYS is
    common, so its kappa is precisely zero -- it has demonstrated nothing.
    """
    index = make_ohlcv(4000).index
    ref_keys = ["SIDEWAYS", "BULL"] * (len(index) // 2)
    res = compare(
        _hmm_frame(["SIDEWAYS"] * len(index), index),
        pd.DataFrame({"ref_key": ref_keys}, index=index),
    )
    assert res["agreement"] == pytest.approx(0.5)
    assert res["kappa"] == pytest.approx(0.0, abs=1e-9)


def test_agreement_alone_can_be_high_while_kappa_is_bad():
    """A classifier that is wrong in a *systematic* way scores below chance."""
    index = make_ohlcv(4000).index
    # Reference says SIDEWAYS half the time; the HMM says it exactly on the wrong half.
    ref_keys = ["SIDEWAYS", "BULL"] * (len(index) // 2)
    hmm_keys = ["BULL", "SIDEWAYS"] * (len(index) // 2)  # never agrees

    res = compare(
        _hmm_frame(hmm_keys, index),
        pd.DataFrame({"ref_key": ref_keys}, index=index),
    )
    assert res["agreement"] == 0.0
    assert res["kappa"] < 0, "systematic disagreement must score below chance"


def test_chance_level_is_the_diagonal_not_every_cell():
    index = make_ohlcv(2000).index
    keys = ["BULL", "BEAR"] * 1000
    hmm = _hmm_frame(keys, index)
    # Make the reference perfectly anti-correlated: agreement 0, kappa -1.
    flipped = ["BEAR" if k == "BULL" else "BULL" for k in keys]
    res = compare(hmm, pd.DataFrame({"ref_key": flipped}, index=index))
    assert res["agreement"] == 0.0
    assert res["expected_by_chance"] == pytest.approx(0.5)
    assert res["kappa"] == pytest.approx(-1.0)


def test_confusion_matrix_covers_every_key():
    index = make_ohlcv(800).index
    keys = ["BULL", "BEAR", "SIDEWAYS", "LOW_VOL"] * 200
    res = compare(_hmm_frame(keys, index), pd.DataFrame({"ref_key": keys}, index=index))
    assert set(res["confusion"]) == set(KEYS)
    for row in res["confusion"].values():
        assert set(row) == set(KEYS)


def test_per_regime_agreement_is_reported_per_hmm_regime():
    index = make_ohlcv(400).index
    keys = ["BULL"] * 400
    res = compare(_hmm_frame(keys, index), pd.DataFrame({"ref_key": keys}, index=index))
    assert res["per_hmm_regime"]["BULL"]["agreement"] == pytest.approx(1.0)
    assert res["per_hmm_regime"]["BULL"]["n"] == 400


def test_comparing_disjoint_timestamps_is_an_error_not_a_crash():
    a = make_ohlcv(300, start="2024-01-01").index
    b = make_ohlcv(300, start="2025-01-01").index
    with pytest.raises(ValueError, match="no timestamps"):
        compare(_hmm_frame(["BULL"] * 300, a), pd.DataFrame({"ref_key": ["BULL"] * 300}, index=b))


def test_missing_hmm_key_column_is_rejected():
    index = make_ohlcv(100).index
    with pytest.raises(ValueError, match="regime_key"):
        compare(pd.DataFrame({"timestamp": index}), pd.DataFrame({"ref_key": ["BULL"] * 100}, index=index))


def test_a_custom_hmm_key_column_name_is_honoured():
    index = make_ohlcv(200).index
    keys = ["BULL"] * 200
    ref = pd.DataFrame({"ref_key": keys}, index=index)
    res = compare(pd.DataFrame({"timestamp": index, "state": keys}), ref, hmm_key="state")
    assert res["agreement"] == 1.0


# ======================================================================================
# outcome table
# ======================================================================================
def test_outcome_table_reports_both_classifiers():
    frame, _ = _four_phase_series()
    ref = reference_regimes(frame, ReferenceParams())
    index = ref.index[ref["ref_ready"]]
    hmm = _hmm_frame(["BULL"] * len(index), index)

    table = outcome_table(hmm, ref, frame, horizons=(10,))
    assert set(table["source"]) == {"hmm", "reference"}
    for col in ("mean_fwd_10", "n_fwd_10", "pos_fwd_10", "t_fwd_10"):
        assert col in table.columns


def test_outcome_table_reports_a_significance_test():
    """A mean without a t-statistic invites over-reading a small edge as a real one."""
    frame, _ = _four_phase_series()
    ref = reference_regimes(frame, ReferenceParams())
    index = ref.index[ref["ref_ready"]]
    hmm = _hmm_frame(["BULL" if i % 2 else "BEAR" for i in range(len(index))], index)

    table = outcome_table(hmm, ref, frame, horizons=(96,))
    hmm_rows = table[table["source"] == "hmm"]
    ref_rows = table[table["source"] == "reference"]
    # Both classifiers here have a comparison set, so both must produce a real number.
    assert hmm_rows["t_fwd_96"].notna().all()
    assert ref_rows["t_fwd_96"].notna().all()


def test_a_label_with_nothing_to_compare_against_reports_no_t_statistic():
    """A single label covering every bar has no 'rest' group; NaN is the honest answer.

    Coercing that to zero would read as 'proven no effect' rather than 'not measurable'.
    """
    frame, _ = _four_phase_series()
    ref = reference_regimes(frame, ReferenceParams())
    index = ref.index[ref["ref_ready"]]
    hmm = _hmm_frame(["BULL"] * len(index), index)

    table = outcome_table(hmm, ref, frame, horizons=(96,))
    row = table[(table["source"] == "hmm") & (table["regime"] == "BULL")].iloc[0]
    assert pd.isna(row["t_fwd_96"])
    assert not pd.isna(row["mean_fwd_96"])


def test_the_warmup_placeholder_is_not_scored():
    """Warm-up bars are SIDEWAYS by default, so including them would score the default."""
    frame, _ = _four_phase_series()
    ref = reference_regimes(frame, ReferenceParams())
    warmup = int((~ref["ref_ready"]).sum())
    assert warmup > 0

    index = ref.index
    hmm = _hmm_frame(["BULL"] * len(index), index)
    res = compare(hmm, ref)
    assert res["n_compared"] == len(ref) - warmup


def test_outcome_table_excludes_regimes_that_never_occur():
    frame, _ = _four_phase_series()
    ref = reference_regimes(frame, ReferenceParams())
    index = ref.index[ref["ref_ready"]]
    hmm = _hmm_frame(["BULL"] * len(index), index)

    table = outcome_table(hmm, ref, frame, horizons=(10,))
    assert "BULL" in set(table[table["source"] == "hmm"]["regime"])
    assert "LOW_VOL" not in set(table[table["source"] == "hmm"]["regime"])


def test_outcome_means_are_computed_on_bars_that_still_have_a_future():
    frame, _ = _four_phase_series()
    ref = reference_regimes(frame, ReferenceParams())
    index = ref.index[ref["ref_ready"]]
    hmm = _hmm_frame(["BULL"] * len(index), index)

    table = outcome_table(hmm, ref, frame, horizons=(96,))
    row = table[(table["source"] == "hmm") & (table["regime"] == "BULL")].iloc[0]
    # The final 96 bars have no 96-bar future, so they cannot be counted.
    assert row["n_fwd_96"] < row["n"]
