"""No-lookahead / leakage tests.

The claim this file exists to defend: *nothing* in the live signal can depend on a bar
that closes after the bar being labelled. Three separate layers are checked, because
each can fail on its own:

1. **Feature layer** - truncating the input must not change any feature at or before
   the cut. This catches centred windows, ``bfill``, negative ``shift`` and forward fill.
2. **Scaling layer** - the scaler must be fitted on the training slice only.
3. **Decoding layer** - the filtered posterior at bar T must not move when later bars
   are appended. This catches an accidental use of the smoothed posterior.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.features import assert_no_future_dependence, compute_features
from src.hmm_model import forward_filter, smoothed_posteriors
from src.scaling import check_no_scaler_leakage, fit_scaler_on


# ---------------------------------------------------------------------------
# 1. Feature layer
# ---------------------------------------------------------------------------
def test_truncating_input_does_not_change_past_features(ohlcv, base_cfg):
    """The core empirical audit: recompute on a prefix, compare on the overlap."""
    full = compute_features(ohlcv, base_cfg).frame

    for cut in (700, 1200, 1800, 2400):
        truncated_bundle = compute_features(ohlcv.iloc[:cut], base_cfg)
        truncated = truncated_bundle.frame
        overlap = truncated.index.intersection(full.index)
        assert len(overlap) > 100, f"cut={cut} left too little overlap to be meaningful"

        left = full.loc[overlap, full.columns]
        right = truncated.loc[overlap, truncated.columns]
        diff = np.abs(left.to_numpy(dtype="float64") - right.to_numpy(dtype="float64"))
        worst = float(np.nanmax(diff))
        assert worst == 0.0, (
            f"cut={cut}: features changed by up to {worst:.3e} when future bars were "
            f"removed. Column-wise worst: "
            f"{full.columns[int(np.nanargmax(np.nanmax(diff, axis=0)))]}"
        )


def test_mutating_the_future_changes_nothing_up_to_the_cut(ohlcv, base_cfg):
    """Corrupting every bar after the cut must leave the earlier features bit-identical.

    Stronger than truncation: a ``bfill`` or a forward-looking resample would still
    propagate the corrupted values backwards.
    """
    cut = 1500
    baseline = compute_features(ohlcv, base_cfg).frame

    tampered = ohlcv.copy()
    future = tampered.index >= ohlcv.index[cut]
    tampered.loc[future, ["open", "high", "low", "close"]] *= 3.7
    tampered.loc[future, "volume"] *= 11.0

    after = compute_features(tampered, base_cfg).frame
    overlap = baseline.index[baseline.index < ohlcv.index[cut]]
    diff = np.abs(
        baseline.loc[overlap].to_numpy(dtype="float64")
        - after.loc[overlap].to_numpy(dtype="float64")
    )
    assert np.nanmax(diff) == 0.0, f"future tampering leaked backwards ({np.nanmax(diff):.3e})"


def test_built_in_probe_reports_no_leaks(ohlcv, base_cfg):
    probe = assert_no_future_dependence(ohlcv, base_cfg, n_probe=4, min_rows=600)
    assert not probe.empty
    leak_col = "leaks" if "leaks" in probe.columns else probe.columns[-1]
    assert int(probe[leak_col].sum()) == 0, probe[probe[leak_col] > 0].to_string()
    if "max_abs_diff" in probe.columns:
        assert float(probe["max_abs_diff"].max()) == 0.0


def test_appending_future_bars_does_not_change_filtered_posterior(fitted):
    """Decoding layer: P(z_T | y_1..y_T) must ignore y_{T+1..}."""
    model, Xs = fitted
    cut = len(Xs) - 200

    full, _ = forward_filter(model.hmm, Xs)
    prefix, _ = forward_filter(model.hmm, Xs.iloc[:cut])

    assert np.abs(full[:cut] - prefix).max() == 0.0, (
        "filtered posterior changed when future bars were appended - the filter is "
        "not causal"
    )


def test_smoothed_posterior_does_use_the_future(fitted):
    """The mirror image: smoothing *must* differ, which is why it is research-only.

    Smoothing is deliberately **not** prefix-stable - the last bars of a prefix cannot
    see the observations that follow it. Asserting both halves is what pins the
    distinction down: smoothing reacts to the future, and the filtered filter does not.
    """
    model, Xs = fitted
    cut = len(Xs) - 200
    full_filtered, _ = forward_filter(model.hmm, Xs)
    prefix_filtered, _ = forward_filter(model.hmm, Xs.iloc[:cut])
    smoothed_full = smoothed_posteriors(model.hmm, Xs)
    smoothed_prefix = smoothed_posteriors(model.hmm, Xs.iloc[:cut])

    # Smoothing sees strictly more information than filtering.
    assert np.abs(smoothed_full - full_filtered).max() > 1e-3

    # Near the end of a prefix, smoothing cannot know what comes next, so the two
    # smoothing runs must disagree there. The filtered runs agree exactly.
    tail = slice(cut - 20, cut)
    assert np.abs(smoothed_full[tail] - smoothed_prefix[tail]).max() > 1e-6
    assert np.abs(full_filtered[:cut] - prefix_filtered).max() == 0.0


# ---------------------------------------------------------------------------
# 2. Scaling layer
# ---------------------------------------------------------------------------
def test_scaler_is_fitted_on_the_training_slice_only(features, small_cfg):
    X = features.frame.loc[:, features.hmm_columns]
    split = int(len(X) * 0.7)
    train, future = X.iloc[:split], X.iloc[split:]

    scaler = fit_scaler_on(train, small_cfg)
    report = check_no_scaler_leakage(scaler, future)

    assert report["leak"] is False
    # fit_start / fit_end are persisted as strings so they survive a JSON round-trip.
    assert pd.Timestamp(scaler.fit_start) == pd.Timestamp(train.index[0])
    assert pd.Timestamp(scaler.fit_end) == pd.Timestamp(train.index[-1])

    # The decisive check: refitting on train+future must change the scaler, proving
    # the scaler above saw only the training slice.
    leaky = fit_scaler_on(X, small_cfg)
    assert not np.allclose(scaler.transform(train).mean(), leaky.transform(train).mean())


def test_scaler_transform_does_not_mutate_training_statistics(features, small_cfg):
    X = features.frame.loc[:, features.hmm_columns]
    split = int(len(X) * 0.7)
    train = X.iloc[:split]

    scaler = fit_scaler_on(train, small_cfg)
    before = scaler.transform(train).mean().to_numpy(dtype="float64")
    scaler.transform(X)                       # transforming the future must not refit
    scaler.transform(X.iloc[split:].iloc[::-1])
    after = scaler.transform(train).mean().to_numpy(dtype="float64")

    assert np.allclose(before, after, atol=0.0), "scaler statistics drifted after transform"


def test_winsorization_limits_use_training_data(features, base_cfg):
    """A future outlier must be clipped to a training-derived bound, not propagated.

    Note the clip bounds live in *raw* units and the scaler is then re-fitted on the
    clipped training data, so the worst standardised output can sit a little above
    ``winsorize_z``. The property under test is that the shock is bounded and that it
    leaves the already-computed training rows untouched.
    """
    X = features.frame.loc[:, features.hmm_columns]
    split = int(len(X) * 0.7)
    train = X.iloc[:split]

    cfg = Config(base_cfg.as_dict())
    cfg.set("scaling.winsorize_z", 3.0)
    scaler = fit_scaler_on(train, cfg)

    shocked = X.copy()
    shocked.iloc[split:, shocked.columns.get_indexer(["log_return_15m"])] = 500.0
    out = scaler.transform(shocked)

    # 1. Training rows are unaffected by what happens later in the frame.
    assert np.array_equal(out.iloc[:split].to_numpy(), scaler.transform(train).to_numpy())

    # 2. The 500.0 shock is clipped to a small range instead of dominating the model.
    assert float(np.abs(out.iloc[split:].to_numpy(dtype="float64")).max()) < 10.0

    # 3. The clip bounds are exactly the training mean +/- z * training sigma.
    raw = train.to_numpy(dtype="float64")
    mu, sigma = raw.mean(axis=0), raw.std(axis=0, ddof=1)
    assert np.allclose(scaler._lower, mu - 3.0 * sigma)
    assert np.allclose(scaler._upper, mu + 3.0 * sigma)


def test_feature_matrix_used_by_hmm_excludes_price_levels(features):
    """Raw price levels must never reach the HMM: they are non-stationary."""
    forbidden = {"ema_20", "ema_50", "ema_100", "atr_raw", "high_low_range", "volume_sma"}
    assert not (set(features.hmm_columns) & forbidden)
