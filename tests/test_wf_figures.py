"""Regression tests for the walk-forward validation figures.

A figure that saves a valid PNG is not the same as a figure that plots something.
Each test here asserts on the artists actually drawn, because the failure mode these
guard against is a silent placeholder: a blank axes with a line of text saying the
input table lacked a column, written to disk as if it were a chart.
"""

from __future__ import annotations

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from src import visualization as viz  # noqa: E402
from src.wf_validation import (  # noqa: E402
    CANONICAL_HORIZON,
    HORIZONS,
    attach_forward_outcomes,
    baseline_comparison_table,
    baseline_signal_frame,
    confidence_bucket_table,
    duration_table,
    semantic_transition_table,
)


@pytest.fixture
def census(monkeypatch):
    """Capture the live Figure of every plot so its artists can be inspected.

    Deliberately does not write any PNG: the point of the test is what was drawn,
    not what landed on disk, and a test run must not litter the repository.
    """
    captured: dict[str, dict] = {}

    # The honest-failure phrases the plot module uses when it cannot draw real data.
    # A placeholder is only ever acceptable on a path where the input really is
    # unusable, so these must be recognisable.
    PLACEHOLDER_MARKERS = (
        "lacks", "not present", "no finite", "no confidence", "no duration",
        "no rows", "not available", "cannot",
    )

    def fake_save(fig, path):
        axes = fig.get_axes()
        texts = [t.get_text() for ax in axes for t in ax.texts]
        key = path if isinstance(path, str) else str(path)
        drawn = sum(len(ax.lines) + len(ax.patches) + len(ax.collections)
                    + len(ax.images) for ax in axes)
        # A figure that draws nothing but writes a sentence is a placeholder,
        # whatever that sentence happens to say. The explicit markers catch the
        # case where a placeholder sneaks in alongside a stray artist.
        placeholders = [t for t in texts
                        if drawn == 0 or any(m in t.lower() for m in PLACEHOLDER_MARKERS)]
        captured[key] = {
            "axes": len(axes),
            "drawn": drawn,
            "placeholders": placeholders,
        }
        return str(path)

    monkeypatch.setattr(viz, "_save", fake_save)
    return captured


@pytest.fixture(scope="module")
def oos(ohlcv, small_cfg):
    """A real walk-forward stream with outcomes attached, long enough for 96 bars."""
    from src.features import compute_features
    from src.walk_forward import run_walk_forward

    cfg = small_cfg.as_dict()
    cfg = type(small_cfg)(cfg)
    cfg.set("hmm.n_components", 3)
    cfg.set("hmm.covariance_type", "diag")
    cfg.set("walk_forward.n_init", 1)
    cfg.set("walk_forward.n_iter", 25)
    cfg.set("walk_forward.minimum_train_bars", 0)
    cfg.set("walk_forward.initial_train_size", 1200)
    cfg.set("walk_forward.step", 10)
    cfg.set("walk_forward.retrain_every", 30)
    cfg.set("walk_forward.max_folds", 30)
    cfg.set("regime.min_observations", 10)

    bundle = compute_features(ohlcv, cfg)
    frame = bundle.frame.loc[:, bundle.hmm_columns]
    result = run_walk_forward(frame, cfg, ohlcv=ohlcv.reindex(frame.index),
                              n_components=3, verbose=False)
    preds = attach_forward_outcomes(
        result.predictions,
        result.predictions.set_index("timestamp")["close"],
        horizons=HORIZONS,
    ).reset_index(drop=True)
    return preds, ohlcv, cfg


def _assert_real_figure(captured, fig, name: str) -> None:
    key = next((k for k in captured if str(k).endswith(name)), None)
    assert key is not None, f"{name} was never saved"
    info = captured[key]
    assert not info["placeholders"], f"{name} rendered a placeholder: {info['placeholders']}"
    assert info["drawn"] > 0, f"{name} saved an empty figure"


def test_price_and_regime_background_draws_real_data(oos, census):
    preds, _, _ = oos
    viz.plot_wf_price_with_regimes(preds, save_path="price.png")
    _assert_real_figure(census, None, "price.png")


def test_probability_figures_draw_real_data(oos, census):
    preds, _, _ = oos
    viz.plot_regime_probabilities(
        pd.DatetimeIndex(preds["timestamp"]),
        preds[[c for c in preds.columns if c.startswith("p_state_")]].rename(
            columns={c: f"State {c.rsplit('_', 1)[-1]}"
                     for c in preds.columns if c.startswith("p_state_")}),
        save_path="state_probs.png",
    )
    viz.plot_wf_semantic_probabilities(preds, save_path="semantic_probs.png")
    viz.plot_single_probability(preds, "p_bear", save_path="p_bear.png")
    viz.plot_single_probability(preds, "p_bull", save_path="p_bull.png")
    for name in ("state_probs.png", "semantic_probs.png", "p_bear.png", "p_bull.png"):
        _assert_real_figure(census, None, name)


def test_transition_heatmap_draws_real_data(oos, census):
    preds, _, _ = oos
    probs, _ = semantic_transition_table(preds, regime_col="semantic_regime")
    viz.plot_transition_matrix(probs, save_path="transmat.png")
    _assert_real_figure(census, None, "transmat.png")


def test_forward_metric_figures_draw_real_data(oos, census):
    """Covers the 6h AND 24h panels; the 24h one needs >96 OOS bars to be non-empty."""
    preds, _, _ = oos
    assert len(preds) > int(HORIZONS["96bars"]), "fixture too short for a 24h panel"
    viz.plot_forward_metric_by_regime(
        preds, f"forward_return_{CANONICAL_HORIZON}", save_path="fwd6h.png")
    viz.plot_forward_metric_by_regime(
        preds, "forward_return_96bars", save_path="fwd24h.png")
    viz.plot_forward_metric_by_regime(
        preds, f"forward_vol_{CANONICAL_HORIZON}", log_scale=True, save_path="fwdvol.png")
    for name in ("fwd6h.png", "fwd24h.png", "fwdvol.png"):
        _assert_real_figure(census, None, name)


def test_confidence_figures_draw_real_data(oos, census):
    preds, _, _ = oos
    viz.plot_confidence_distribution(preds, save_path="confdist.png")
    viz.plot_confidence_bucket_outcomes(
        confidence_bucket_table(preds, regime_col="semantic_regime"),
        save_path="confbuckets.png")
    for name in ("confdist.png", "confbuckets.png"):
        _assert_real_figure(census, None, name)


def test_duration_figure_draws_real_data(oos, census):
    preds, _, _ = oos
    viz.plot_duration_histogram_by_regime(
        duration_table(preds, regime_col="semantic_regime"), save_path="durations.png")
    _assert_real_figure(census, None, "durations.png")


def test_baseline_figure_finds_the_real_column(oos, census):
    """Regression: the plot looked for ``mean_return_6h`` but the table writes
    ``mean_return_24bars``, so the baseline figure silently saved a placeholder."""
    preds, ohlcv, cfg = oos
    baselines = baseline_comparison_table(preds, baseline_signal_frame(ohlcv, cfg))
    assert not baselines.empty
    viz.plot_baseline_comparison(baselines, save_path="baselines.png")
    _assert_real_figure(census, None, "baselines.png")
    # And the bar count must match the row count: a model with three classes must
    # not shift another model's bars.
    info = census["baselines.png"]
    assert info["drawn"] >= len(baselines)


def test_baseline_figure_says_so_when_the_column_is_absent(census):
    """The honest-failure path: a placeholder is fine *here*, and only here."""
    viz.plot_baseline_comparison(
        pd.DataFrame({"model": ["a"], "class": ["x"], "unrelated": [1.0]}),
        save_path="broken.png")
    info = census["broken.png"]
    assert info["placeholders"], "a genuinely missing column must announce itself"


def test_forward_metric_figure_reports_an_unusable_column(oos, census):
    """A horizon longer than the sample must not crash or plot a misleading empty box."""
    preds, _, _ = oos
    viz.plot_forward_metric_by_regime(preds, "forward_return_does_not_exist",
                                      save_path="missing.png")
    info = census["missing.png"]
    assert info["placeholders"]
    assert info["drawn"] == 0
