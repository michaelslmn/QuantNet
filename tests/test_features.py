"""Feature-engineering tests.

These check the *definitions* against independent reference implementations, not just
that the code runs. A feature set that is self-consistently wrong (every column shifted
by one bar, say) would pass a smoke test but fail here.
"""

from __future__ import annotations

import numpy as np

from src.config import Config
from src.features import compute_features


def test_required_indicators_are_computed(ohlcv, base_cfg):
    bundle = compute_features(ohlcv, base_cfg)
    produced = set(bundle.frame.columns)

    # Every indicator family named in the brief must be present somewhere, either as
    # an HMM input or as retained evidence.
    for name in [
        "log_return_15m", "return_1h", "return_3h", "return_6h",
        "realized_vol_1h", "realized_vol_3h", "realized_vol_6h",
        "realized_vol_annualized", "atr_raw", "atr_percent",
        "ema_20", "ema_50", "ema_100", "ema_slope",
        "rsi", "rsi_scaled", "roc", "macd", "macd_histogram",
        "high_low_range", "close_position_in_range", "range_percent",
        "range_zscore", "volume_change", "volume_zscore", "volume_sma",
        "adx", "plus_di", "minus_di",
    ]:
        assert name in produced, f"missing feature {name!r}"


def test_no_nan_or_inf_after_warmup(features):
    frame = features.frame
    assert len(frame) > 0
    assert not frame.isna().to_numpy().any(), "NaN survived the warm-up trim"
    values = frame.to_numpy(dtype="float64")
    assert np.isfinite(values).all(), "non-finite value in the feature matrix"


def test_warmup_is_dropped_exactly(ohlcv, base_cfg):
    bundle = compute_features(ohlcv, base_cfg)
    warmup = int(base_cfg.get("features.warmup_bars", 200))
    assert bundle.n_rows == len(ohlcv) - warmup
    # The first retained row is the one right after the warm-up window.
    assert bundle.frame.index[0] == ohlcv.index[warmup]


def test_log_return_matches_definition(ohlcv, base_cfg):
    bundle = compute_features(ohlcv, base_cfg)
    close = ohlcv["close"].astype("float64")
    expected = np.log(close / close.shift(1))
    got = bundle.frame["log_return_15m"]
    # Both series are trimmed to the same window; compare on the overlap.
    common = got.index
    assert np.allclose(got.to_numpy(), expected.reindex(common).to_numpy(), atol=1e-12)


def test_realized_vol_matches_definition(ohlcv, base_cfg):
    """realized_vol_1h is the *horizon* realized volatility: sigma(4 bars) * sqrt(4).

    This is root-sum-of-squares over the window, i.e. the integrated volatility of the
    hour, not the per-bar sigma. The convention matters when comparing these columns
    against another library's ``realized_vol``.
    """
    bundle = compute_features(ohlcv, base_cfg)
    close = ohlcv["close"].astype("float64")
    ret = np.log(close / close.shift(1))
    got = bundle.frame["realized_vol_1h"]
    expected = ret.rolling(4).std(ddof=1) * np.sqrt(4)
    assert np.allclose(got.to_numpy(), expected.reindex(got.index).to_numpy(), atol=1e-12)


def test_annualized_vol_is_annualized(ohlcv, base_cfg):
    """The annualized column must equal a per-bar sigma scaled by sqrt(bars per year)."""
    bundle = compute_features(ohlcv, base_cfg)
    close = ohlcv["close"].astype("float64")
    ret = np.log(close / close.shift(1))
    day = 96
    expected = ret.rolling(day).std(ddof=1) * np.sqrt(day * 365.0)
    got = bundle.frame["realized_vol_annualized"]
    assert np.allclose(got.to_numpy(), expected.reindex(got.index).to_numpy(), rtol=1e-10)


def test_longer_horizon_has_larger_realized_vol(ohlcv, base_cfg):
    """Longer horizons accumulate more variance, so vol must be non-decreasing in span."""
    bundle = compute_features(ohlcv, base_cfg)
    f = bundle.frame
    assert (f["realized_vol_6h"] >= f["realized_vol_1h"]).mean() > 0.9
    assert (f["realized_vol_3h"] >= f["realized_vol_1h"]).mean() > 0.9


def test_rsi_is_bounded(ohlcv, base_cfg):
    bundle = compute_features(ohlcv, base_cfg)
    rsi = bundle.frame["rsi"]
    assert rsi.min() >= 0.0 and rsi.max() <= 100.0
    scaled = bundle.frame["rsi_scaled"]
    assert scaled.min() >= -1.0 - 1e-9 and scaled.max() <= 1.0 + 1e-9


def test_adx_is_non_negative(ohlcv, base_cfg):
    bundle = compute_features(ohlcv, base_cfg)
    assert (bundle.frame["adx"] >= 0).all()
    assert (bundle.frame["adx"] <= 100).all()


def test_close_position_in_range_is_bounded(ohlcv, base_cfg):
    bundle = compute_features(ohlcv, base_cfg)
    cpr = bundle.frame["close_position_in_range"]
    assert cpr.min() >= 0.0 and cpr.max() <= 1.0


def test_bar_lag_delays_features_by_n_bars(ohlcv, base_cfg):
    """bar_lag=k must make row T carry the features that bar T-k would have produced.

    The index is unchanged - the *values* move down by k rows - so the first k rows
    have no counterpart in the unlagged (already warm-up-trimmed) frame and are
    skipped. Everything compared is still strictly causal, just one bar staler.
    """
    base = compute_features(ohlcv, base_cfg)
    lag = 3
    lagged_cfg = Config(base_cfg.as_dict())
    lagged_cfg.set("features.bar_lag", lag)
    lagged = compute_features(ohlcv, lagged_cfg)

    assert lagged.frame.index.equals(base.frame.index)
    assert lagged.bar_lag == lag

    expected = base.frame.shift(lag)
    for column in base.hmm_columns:
        a = lagged.frame[column].to_numpy(dtype="float64")[lag:]
        b = expected[column].to_numpy(dtype="float64")[lag:]
        assert np.allclose(a, b, atol=1e-12), f"{column} not lagged by {lag}"


def test_bar_lag_zero_is_identity(ohlcv, base_cfg):
    base = compute_features(ohlcv, base_cfg)
    assert base.bar_lag == 0
    zero_cfg = Config(base_cfg.as_dict())
    zero_cfg.set("features.bar_lag", 0)
    assert compute_features(ohlcv, zero_cfg).frame.equals(base.frame)


def test_include_list_restricts_hmm_inputs(ohlcv, small_cfg):
    bundle = compute_features(ohlcv, small_cfg)
    assert bundle.hmm_columns == list(small_cfg.get("features.include"))


def test_evidence_columns_are_not_hmm_inputs(features):
    overlap = set(features.hmm_columns) & set(features.evidence_columns)
    assert not overlap, f"price-level evidence leaked into the HMM: {overlap}"


def test_too_short_input_yields_no_rows(ohlcv, base_cfg):
    """A 50-bar input cannot fill a 200-bar warm-up.

    Returning an empty frame (rather than raising) keeps the contract simple: callers
    already raise a clear "not enough history" error, and detection needs to raise that
    message rather than a feature-engineering one.
    """
    bundle = compute_features(ohlcv.iloc[:50], base_cfg)
    assert bundle.n_rows == 0
    assert bundle.frame.empty


def test_feature_summary_is_reported(features):
    summary = features.summary()
    assert not summary.empty
    assert "feature" in summary.columns
    assert "role" in summary.columns
    roles = set(summary["role"])
    assert "hmm_input" in roles
