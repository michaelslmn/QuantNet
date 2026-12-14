"""Walk-forward (out-of-sample) isolation tests.

The point of walk-forward is that a regime is described only from bars that had
already closed when it was called. These tests assert that: training slices stop
before the first out-of-sample bar, scalers are refit per fold without seeing OOS
data, the filter state is carried causally across fold boundaries, and the alignment
step cannot leak future behaviour into historical labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.hmm_model import forward_filter
from src.walk_forward import run_walk_forward

# ``wf_cfg``, ``wf_result`` and ``wf_preds`` are shared session fixtures in
# tests/conftest.py so the validation tests can assert against the same
# prediction schema without fitting a second model.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _probabilities(preds):
    """The per-state probability matrix, columns ordered by state index."""
    p_cols = sorted(c for c in preds.columns if c.startswith("p_state_"))
    return preds[p_cols].to_numpy(dtype="float64")


# ---------------------------------------------------------------------------
# Shape and bookkeeping
# ---------------------------------------------------------------------------
def test_walk_forward_produces_out_of_sample_bars(wf_result, wf_preds):
    assert len(wf_result.folds) > 0
    assert not wf_preds.empty
    assert wf_preds["posterior_type"].eq("filtered").all()

    summary = wf_result.to_dict()
    assert summary["n_folds"] == len(wf_result.folds)
    assert summary["n_oos_bars"] == len(wf_preds)
    assert pd.Timestamp(summary["oos_start"]) == pd.Timestamp(wf_preds["timestamp"].iloc[0])
    assert pd.Timestamp(summary["oos_end"]) == pd.Timestamp(wf_preds["timestamp"].iloc[-1])


def test_predictions_are_ordered_and_unique(wf_preds):
    stamps = pd.to_datetime(wf_preds["timestamp"])
    assert stamps.is_monotonic_increasing
    assert not stamps.duplicated().any(), "an OOS bar was predicted twice"
    assert wf_preds["fold"].is_monotonic_increasing


def test_state_probabilities_are_valid(wf_preds, wf_cfg):
    p_cols = [c for c in wf_preds.columns if c.startswith("p_state_")]
    assert len(p_cols) == 2
    block = wf_preds[p_cols].to_numpy(dtype="float64")
    assert np.all(block >= 0.0)
    assert np.allclose(block.sum(axis=1), 1.0, atol=1e-9)
    assert wf_preds["state_probability"].between(0.0, 1.0).all()
    assert (wf_preds["confidence_gap"] >= -1e-12).all()


def test_every_bar_is_labelled(wf_preds):
    assert wf_preds["regime_label"].notna().all()
    assert wf_preds["regime_key"].notna().all()
    assert set(wf_preds["regime_key"]) <= {"BULL", "BEAR", "SIDEWAYS", "HIGH_VOL", "LOW_VOL"}


# ---------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------
def test_every_fold_trains_strictly_before_its_oos_block(wf_result, features):
    """No fold may include its own out-of-sample bars in training."""
    for fold in wf_result.folds:
        train_end = pd.Timestamp(fold["train_end"])
        oos_start = pd.Timestamp(fold["oos_start"])
        assert train_end < oos_start, (
            f"fold {fold['fold']} trained on data at/after its OOS start "
            f"({train_end} >= {oos_start})"
        )
        assert fold["n_train"] > 0
        assert fold["n_oos"] > 0


def test_fold_train_windows_never_exceed_the_full_frame(wf_result, features):
    for fold in wf_result.folds:
        assert fold["train_end"] <= str(features.frame.index[-1])


def test_scaler_never_saw_out_of_sample_data(wf_result):
    """The per-fold leakage check must be clean for every fold."""
    checks = wf_result.diagnostics.get("leakage_checks") or []
    assert checks, "walk-forward did not record any leakage checks"
    assert wf_result.diagnostics["scaler_leakage_detected"] is False
    for check in checks:
        assert check["leak"] is False, f"fold {check['fold']} scaler saw OOS data"
        assert pd.Timestamp(check["oos_start"]) > pd.Timestamp(check["fit_end"])


def test_oos_window_starts_after_the_initial_training_size(wf_preds, wf_cfg, features):
    """No OOS bar may fall inside the initial training slice.

    The first OOS bar is the bar immediately *after* the training window, so the
    boundary is inclusive on the OOS side.
    """
    initial = int(wf_cfg.get("walk_forward.initial_train_size"))
    cutoff = pd.Timestamp(features.frame.index[initial])
    assert (pd.to_datetime(wf_preds["timestamp"]) >= cutoff).all()


def test_refitting_only_happens_on_schedule(wf_result, wf_cfg):
    """``retrain_every`` must control how often the model is refit."""
    retrain_every = int(wf_cfg.get("walk_forward.retrain_every"))
    retrained = [f["retrained"] for f in wf_result.folds]
    assert retrained[0] is True, "the first fold must fit a model"
    for fold, flag in enumerate(retrained[1:], start=1):
        assert flag == (fold % retrain_every == 0), f"fold {fold} refit unexpectedly"


# ---------------------------------------------------------------------------
# Causal carry-over between folds
# ---------------------------------------------------------------------------
def test_state_is_carried_across_fold_boundaries(wf_result):
    """At a boundary the filter must resume from the previous posterior, not restart.

    The first fold continues from the training slice's final filtered posterior, and
    every later fold continues from the previous fold's final out-of-sample
    posterior. Restarting from startprob at each boundary would break the chain and
    quietly change every boundary bar.
    """
    records = wf_result.folds
    for record in records:
        carried = record["posterior_at_fold_start"]
        assert carried is not None, f"fold {record['fold']} started with no carried state"
        carried = np.asarray(carried, dtype="float64")
        assert carried.shape == (record["n_components"],)
        assert (carried >= 0).all()
        assert abs(carried.sum() - 1.0) < 1e-9

    preds = wf_result.predictions
    p_cols = sorted(c for c in preds.columns if c.startswith("p_state_"))

    for previous, current in zip(records, records[1:]):
        if current["retrained"]:
            # A refit re-derives the carry from its own training slice instead.
            continue
        carried = np.asarray(current["posterior_at_fold_start"], dtype="float64")
        # The carried vector is in model state order; published rows are in the
        # anchored reference order, so reorder through this fold's mapping.
        aligned = np.empty_like(carried)
        for ref_state, new_state in current["state_mapping"].items():
            aligned[int(ref_state)] = carried[int(new_state)]

        last = preds[preds["fold"] == previous["fold"]]
        assert np.abs(last[p_cols].to_numpy(dtype="float64")[-1] - aligned).max() < 1e-9, (
            f"fold {current['fold']} did not resume from fold {previous['fold']}'s "
            f"final posterior"
        )


def test_walk_forward_matches_an_explicit_two_stage_replication(wf_result, features, wf_cfg):
    """Re-running the first OOS block by hand must reproduce the published posterior.

    This is the strongest practical check of the whole pipeline: it independently fits
    a scaler + HMM on the training slice, decodes the first OOS block from the fitted
    startprob, and confirms the published per-bar probabilities line up.
    """
    from src.hmm_model import fit_gaussian_hmm
    from src.scaling import fit_scaler_on

    frame = features.frame.loc[:, features.hmm_columns]
    first = wf_result.folds[0]
    initial = int(wf_cfg.get("walk_forward.initial_train_size"))
    train = frame.iloc[:initial]
    n_oos = int(first["n_oos"])

    cfg = Config(wf_cfg.as_dict())
    # Walk-forward derives its seeds from hmm.random_state + the *walk_forward* n_init,
    # so mirror that override or the replication fits a different model.
    cfg.set("hmm.n_init", int(wf_cfg.get("walk_forward.n_init")))
    scaler = fit_scaler_on(train, cfg)
    # Mirror the real call: walk-forward uses the configured seeds, not a fixed one.
    model, _ = fit_gaussian_hmm(scaler.transform(train), 2, cfg, seeds=None, verbose=False)

    # The first fold continues from the training slice's final posterior.
    train_alpha, _ = forward_filter(model, scaler.transform(train))
    alpha, _ = forward_filter(
        model, scaler.transform(frame.iloc[initial:initial + n_oos]),
        initial_posterior=train_alpha[-1],
    )

    published = _probabilities(wf_result.predictions)
    block = wf_result.predictions[wf_result.predictions["fold"] == 0]
    assert len(block) == n_oos
    assert np.abs(published[:n_oos] - alpha).max() < 1e-6, (
        "an independent fit/decode of the first OOS block disagrees with walk-forward"
    )


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------
def test_alignment_keeps_a_consistent_regime_meaning(wf_result):
    """After state renumbering, a regime label must not change meaning between folds.

    ``align_states`` exists so that state 2 in fold 0 and state 2 in fold 3 refer to
    the same market behaviour. Without it, a summary table would be a mixture of
    unrelated states.
    """
    mapping = wf_result.diagnostics.get("state_mapping") or {}
    assert mapping, "no reference state mapping was recorded"

    for fold, m in mapping.items():
        keys = sorted(int(k) for k in m.keys())
        values = sorted(int(v) for v in m.values())
        assert keys == values == list(range(len(keys))), (
            f"fold {fold} alignment is not a permutation: {m}"
        )

    # The anchored reference labels must be defined for every state in the mapping.
    labels = wf_result.diagnostics["reference_labels"]
    for m in mapping.values():
        for ref_state in m.values():
            assert int(ref_state) in labels


def test_label_changes_are_recorded(wf_result):
    changes = wf_result.diagnostics.get("label_changes") or []
    for entry in changes:
        assert "fold" in entry


# ---------------------------------------------------------------------------
# Config-driven behaviour
# ---------------------------------------------------------------------------
def test_expanding_window_grows_the_training_slice(features, wf_cfg):
    frame = features.frame.loc[:, features.hmm_columns]
    result = run_walk_forward(
        frame, wf_cfg, ohlcv=None, n_components=2, verbose=False,
    )
    sizes = [f["n_train"] for f in result.folds]
    assert sizes == sorted(sizes), "expanding=True must not shrink the training slice"
    assert sizes[-1] > sizes[0]


def test_rolling_window_keeps_a_bounded_training_slice(features, wf_cfg):
    cfg = Config(wf_cfg.as_dict())
    cfg.set("walk_forward.expanding", False)
    frame = features.frame.loc[:, features.hmm_columns]
    result = run_walk_forward(frame, cfg, ohlcv=None, n_components=2, verbose=False)

    sizes = [f["n_train"] for f in result.folds]
    initial = int(cfg.get("walk_forward.initial_train_size"))
    assert max(sizes) <= initial, "rolling window exceeded its training budget"
    assert sizes[-1] <= sizes[0]


def test_insufficient_history_is_rejected_with_a_useful_error(features, small_cfg):
    frame = features.frame.loc[:, features.hmm_columns]
    cfg = Config(small_cfg.as_dict())
    with pytest.raises(ValueError, match="initial_train_size"):
        run_walk_forward(
            frame, cfg, n_components=2, initial_train_size=len(frame), step=50, verbose=False,
        )


def test_warm_start_flag_is_respected(features, wf_cfg):
    """``warm_start=True`` must not change the published schema.

    Warm starting only alters the EM initialisation; it must never alter what is
    recorded per bar, and it is opt-in because the scaler is refit per fold.
    """
    frame = features.frame.loc[:, features.hmm_columns]

    cold = run_walk_forward(frame, wf_cfg, ohlcv=None, n_components=2, verbose=False)
    warm = run_walk_forward(frame, wf_cfg, ohlcv=None, n_components=2, verbose=False, warm_start=True)

    assert list(cold.predictions.columns) == list(warm.predictions.columns)
    assert len(cold.predictions) == len(warm.predictions)
    assert cold.diagnostics.get("warm_start") is False
    assert warm.diagnostics.get("warm_start") is True
    # Fold boundaries must be unaffected by how EM was initialised.
    assert [f["fold"] for f in cold.folds] == [f["fold"] for f in warm.folds]
    assert [f["train_end"] for f in cold.folds] == [f["train_end"] for f in warm.folds]
    assert cold.diagnostics["scaler_leakage_detected"] is False
    assert warm.diagnostics["scaler_leakage_detected"] is False


def test_summary_table_aggregates_oos_only(wf_result, wf_preds):
    summary = wf_result.summary()
    if summary.empty:
        pytest.skip("no labelled OOS bars for this fixture")
    assert summary["n_bars"].sum() == len(wf_preds)
    assert abs(float(summary["pct_of_oos"].sum()) - 1.0) < 1e-6
    assert summary["mean_confidence"].between(0.0, 1.0).all()
