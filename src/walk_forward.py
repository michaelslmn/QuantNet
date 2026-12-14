"""
Walk-forward (out-of-sample, live-safe) regime validation.

The loop is deliberately literal::

    fit scaler on [0, t0)              # train slice only, never the future
    fit HMM    on [0, t0)
    carry the forward filter state to t0
    decode [t0, t0+step) with the FILTERED posterior   # no peeking
    advance t0, optionally refit, repeat

Two subtleties that most implementations get wrong and that this one handles
explicitly:

**Filter-state carry-over.** The out-of-sample block is *not* decoded from a uniform
start. The forward posterior at the last training bar is a function of training data
only, so handing it to the first out-of-sample bar is both correct and exactly what a
live process would have.

**State renumbering.** A refit can relabel every state. Comparing ``state 2`` in fold 3
with ``state 2`` in fold 7 is meaningless unless the states are matched first. We match
them by optimal assignment (:func:`~src.regime_interpreter.align_states_by_profile`)
against a running reference profile, so ``regime_label`` is comparable over time. This
is what makes "state labels remain consistent after retraining" a testable property
rather than a hope.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Config, load_config
from .hmm_model import forward_filter, fit_gaussian_hmm
from .regime_interpreter import (
    align_states_by_profile,
    assign_regime_labels,
    compute_state_statistics,
)
from .scaling import check_no_scaler_leakage, fit_scaler_on

PROFILE_FIELDS: Tuple[str, ...] = (
    "mean_return", "annualized_vol", "atr_percent", "adx", "rsi", "trend_slope",
    "close_position_in_range", "volume_zscore", "avg_duration", "pct_obs",
)

#: Semantic regimes the validation layer reports on. A HMM state index carries no
#: meaning, so every published row keeps both the raw index and the semantic name.
SEMANTIC_REGIMES: Tuple[str, ...] = ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL")

# The interpreter can also assign a volatility key, so a model with two states may
# end up labelled entirely ``LOW_VOL``/``HIGH_VOL``. Every key that actually appears
# in the reference mapping gets its own column, otherwise the published semantic
# posterior would silently fail to sum to one.
ALL_SEMANTIC_KEYS: Tuple[str, ...] = (
    "BULL", "BEAR", "SIDEWAYS", "HIGH_VOL", "LOW_VOL",
)

#: ``walk_forward.step`` is the historical name; ``test_step`` is the documented one.
#: Both are accepted so old configs and new ones behave identically.
_STEP_KEYS = ("step", "test_step")


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame
    folds: List[Dict[str, Any]] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        """Per-regime out-of-sample behaviour, computed on filtered states only."""
        df = self.predictions
        if df.empty:
            return pd.DataFrame()
        rows: List[Dict[str, Any]] = []
        for label, grp in df.groupby("regime_label", sort=False):
            rows.append({
                "regime_label": label,
                "regime_key": grp["regime_key"].iloc[0],
                "n_bars": int(len(grp)),
                "pct_of_oos": float(len(grp) / len(df)),
                "mean_confidence": float(grp["confidence"].mean()),
                "median_confidence": float(grp["confidence"].median()),
                "mean_future_return_6h": _safe(grp, "future_return_6h", "mean"),
                "mean_future_return_1h": _safe(grp, "future_return_1h", "mean"),
                "mean_future_vol_6h": _safe(grp, "future_vol_6h", "mean"),
                "annualized_vol_during": float(grp["realized_vol_annualized"].mean())
                if "realized_vol_annualized" in grp else np.nan,
                "mean_adx": _safe(grp, "adx", "mean"),
                "avg_spell_bars": _safe(grp, "spell_length", "mean"),
            })
        return pd.DataFrame(rows).sort_values("pct_of_oos", ascending=False).reset_index(drop=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_folds": len(self.folds),
            "n_oos_bars": int(len(self.predictions)),
            "oos_start": None if self.predictions.empty else str(self.predictions["timestamp"].iloc[0]),
            "oos_end": None if self.predictions.empty else str(self.predictions["timestamp"].iloc[-1]),
            "diagnostics": self.diagnostics,
        }


def _safe(group: pd.DataFrame, column: str, how: str) -> float:
    if column not in group.columns:
        return float("nan")
    series = pd.to_numeric(group[column], errors="coerce").dropna()
    if series.empty:
        return float("nan")
    return float(getattr(series, how)())


def _resolve_step(step: Optional[int], wf: Mapping[str, Any], *, default: int = 1) -> int:
    """Explicit argument > ``walk_forward.step`` > ``walk_forward.test_step`` > default.

    ``step`` is the legacy name and ``test_step`` the documented one. An explicit
    ``null`` in the YAML means "not set", so the fallback chain keeps working for
    configs written against either spelling.
    """
    if step is not None:
        return int(step)
    for key in _STEP_KEYS:
        value = wf.get(key, None)
        if value is not None:
            return int(value)
    return int(default)


# ======================================================================================
def run_walk_forward(
    features: pd.DataFrame,
    cfg: Optional[Config] = None,
    *,
    ohlcv: Optional[pd.DataFrame] = None,
    n_components: Optional[int] = None,
    initial_train_size: Optional[int] = None,
    minimum_train_bars: Optional[int] = None,
    step: Optional[int] = None,
    retrain_every: Optional[int] = None,
    max_folds: Optional[int] = None,
    n_init: Optional[int] = None,
    verbose: bool = True,
    warm_start: Optional[bool] = None,
) -> WalkForwardResult:
    """Run the expanding/rolling walk-forward regime evaluation.

    Parameters
    ----------
    features:
        The full causal feature frame (all bars, including the training region).
    ohlcv:
        Optional raw frame, only used to annotate mean volume in the state profiles.
    """
    if cfg is None:
        cfg = load_config()

    wf = cfg.section("walk_forward")
    n_components = int(n_components if n_components is not None else cfg.get("hmm.n_components", 4))
    n = len(features)

    # --- initial training window -------------------------------------------------
    # Either an absolute bar count (legacy `initial_train_size`) or a fraction of the
    # available history (documented default). The fraction is resolved here, against
    # the real row count, so the split cannot silently drift when the data changes.
    configured_size = wf.get("initial_train_size", None)
    fraction = wf.get("initial_train_fraction", None)
    if initial_train_size is not None:
        initial_train_size = int(initial_train_size)
    elif configured_size is not None:
        initial_train_size = int(configured_size)
    elif fraction is not None:
        initial_train_size = int(np.floor(float(fraction) * n))
    else:
        initial_train_size = 10_000
    if minimum_train_bars is None:
        minimum_train_bars = int(wf.get("minimum_train_bars", 0) or 0)
    initial_train_size = max(initial_train_size, int(minimum_train_bars))
    initial_train_size = max(initial_train_size, 20 * n_components)

    # --- test step (bars between consecutive OOS readings) -----------------------
    step = _resolve_step(step, wf, default=1)

    retrain_every = int(retrain_every if retrain_every is not None else wf.get("retrain_every", 96))
    expanding = bool(wf.get("expanding", True))
    align = bool(wf.get("align_states", True))
    max_folds = int(max_folds if max_folds is not None else wf.get("max_folds", 0))
    wf_n_init = int(n_init if n_init is not None else wf.get("n_init", 2))
    if warm_start is None:
        warm_start = bool(wf.get("warm_start", False))
    horizons = {k: int(v) for k, v in (cfg.get("evaluation.future_horizons", {}) or {}).items()}

    step = max(1, step)
    retrain_every = max(1, retrain_every)

    if n <= initial_train_size + step:
        raise ValueError(
            f"Need more than initial_train_size({initial_train_size}) + step({step}) bars; "
            f"only {n} feature rows available. Lower walk_forward.initial_train_size, "
            "lower walk_forward.minimum_train_bars, lower walk_forward.initial_train_fraction, "
            "or supply more data."
        )
    if max_folds <= 0:
        max_folds = int(np.ceil((n - initial_train_size) / step))

    fold_cfg = Config(cfg.as_dict())
    fold_cfg.set("hmm.n_init", wf_n_init)
    fold_cfg.set("hmm.n_iter", int(wf.get("n_iter", 150)))

    reference: Dict[int, Dict[str, Any]] = {}
    fold_records: List[Dict[str, Any]] = []
    rows: List[pd.DataFrame] = []
    leakage_checks: List[Dict[str, Any]] = []
    label_changes: List[Dict[str, Any]] = []

    model = None
    anchored_transmat: Optional[np.ndarray] = None
    last_retrain_fold: Optional[int] = None
    # Identity alignment until the first refit establishes a real mapping. A fold that
    # does not refit reuses the previous mapping, which is correct: the model, and
    # therefore its state numbering, is unchanged.
    mapping: Dict[int, int] = {s: s for s in range(n_components)}
    scaler = None
    alpha_last: Optional[np.ndarray] = None
    ref_labels: Dict[int, str] = {}
    ref_keys: Dict[int, str] = {}
    t0 = initial_train_size
    fold = 0
    started = time.time()

    while t0 < n and fold < max_folds:
        train_start = 0 if expanding else max(0, t0 - initial_train_size)
        train = features.iloc[train_start:t0]
        oos = features.iloc[t0:min(t0 + step, n)]
        if len(train) < 20 * n_components or len(oos) == 0:
            break

        retrained = model is None or (fold % retrain_every == 0)

        if retrained:
            # ---- train slice only ------------------------------------------
            scaler = fit_scaler_on(train, fold_cfg)
            # Warm-start the refit from the previous fold's solution. Only safe when
            # the scaler is NOT refit: with refit_scaler=true each fold has different
            # feature units, so the previous fold's means/covariances are not a valid
            # starting point in the new units. Hence walk_forward.warm_start defaults
            # to false.
            model, diag = fit_gaussian_hmm(
                scaler.transform(train), n_components, fold_cfg,
                seeds=None, verbose=False,
                init_from=model if (model is not None and warm_start) else None,
            )
            model.startprob_ = np.maximum(model.startprob_, 1e-10)
            model.startprob_ = model.startprob_ / model.startprob_.sum()

            # Characterise the states on the training slice using the FILTERED
            # posterior, so the profile describes the behaviour we will actually trade.
            train_scaled = scaler.transform(train)
            train_alpha, _ = forward_filter(model, train_scaled)
            train_states = np.argmax(train_alpha, axis=1)
            train_ohlcv = ohlcv.loc[train.index] if ohlcv is not None else None
            profiles, _ = assign_regime_labels(
                compute_state_statistics(
                    train_states, train, posteriors=train_alpha, ohlcv=train_ohlcv
                ),
                fold_cfg,
            )
            profile_map = {
                int(r["state"]): {f: r.get(f, np.nan) for f in PROFILE_FIELDS}
                for _, r in profiles.iterrows()
            }

            # ---- label alignment across refits ------------------------------
            if align and reference:
                mapping, cost = align_states_by_profile(reference, profile_map)
                anchored = {mapping[s]: profile_map[s] for s in profile_map}
            else:
                mapping = {s: s for s in profile_map}
                anchored = profile_map
                cost = np.empty((0, 0))
            aligned_profiles = pd.DataFrame(anchored).T.reindex(sorted(anchored)).reset_index()
            aligned_profiles = aligned_profiles.rename(columns={"index": "state"})
            aligned_profiles["state"] = aligned_profiles["state"].astype(int)
            aligned_profiles, audits = assign_regime_labels(aligned_profiles, fold_cfg)

            new_ref_labels = {
                int(r["state"]): str(r["label"]) for _, r in aligned_profiles.iterrows()
            }
            new_ref_keys = {
                int(r["state"]): str(r["regime_key"]) for _, r in aligned_profiles.iterrows()
            }
            if ref_labels:
                for s, lab in new_ref_labels.items():
                    prev = ref_labels.get(s)
                    if prev is not None and prev != lab:
                        label_changes.append({
                            "fold": fold, "state": s, "previous_label": prev, "new_label": lab,
                        })
            ref_labels, ref_keys = new_ref_labels, new_ref_keys

            if reference:
                blended: Dict[int, Dict[str, Any]] = {}
                for s, prof in profile_map.items():
                    tgt = mapping[s]
                    if tgt in reference:
                        blended[tgt] = {
                            f: 0.7 * reference[tgt].get(f, 0.0) + 0.3 * prof.get(f, 0.0)
                            for f in PROFILE_FIELDS
                        }
                    else:
                        blended[tgt] = prof
                reference = blended
            else:
                reference = dict(profile_map)

            # Anchored transition matrix for this refit: model state -> reference state
            # on both axes, so it can be compared against an out-of-sample transition
            # matrix computed on the aligned regime path.
            anchored_transmat = np.zeros((n_components, n_components), dtype="float64")
            for i in range(n_components):
                for j in range(n_components):
                    anchored_transmat[mapping[i], mapping[j]] = float(model.transmat_[i, j])
            last_retrain_fold = fold

            alpha_train, _ = forward_filter(model, train_scaled)
            alpha_last = alpha_train[-1].copy()

            fold_records.append({
                "fold": fold,
                "train_start": str(train.index[0]),
                "train_end": str(train.index[-1]),
                "n_train": int(len(train)),
                "oos_start": str(oos.index[0]),
                "oos_end": str(oos.index[-1]),
                "n_oos": int(len(oos)),
                "retrained": True,
                "best_seed": diag.get("best_seed"),
                "log_likelihood": float(diag.get("log_likelihood", np.nan)),
                "converged": bool(diag.get("converged", True)),
                "n_components": n_components,
                # Renumbering applied to this fold's OOS states, keyed by the model's
                # own state index -> the anchored reference state.
                "state_mapping": {int(k): int(v) for k, v in mapping.items()},
                # Posterior carried in from the previous fold (None on the first fold,
                # which correctly starts from the fitted startprob instead).
                "posterior_at_fold_start": (
                    None if alpha_last is None else [float(p) for p in alpha_last]
                ),
                "labels": dict(ref_labels),
                "scaler_fit_end": scaler.fit_end,
            })
        else:
            fold_records.append({
                "fold": fold,
                "train_start": str(train.index[0]),
                "train_end": str(train.index[-1]),
                "n_train": int(len(train)),
                "oos_start": str(oos.index[0]),
                "oos_end": str(oos.index[-1]),
                "n_oos": int(len(oos)),
                "retrained": False,
                "n_components": n_components,
                "state_mapping": {int(k): int(v) for k, v in mapping.items()},
                "posterior_at_fold_start": (
                    None if alpha_last is None else [float(p) for p in alpha_last]
                ),
            })

        # ---- decode the out-of-sample block, causally ----------------------
        oos_scaled = scaler.transform(oos)
        alpha, _ = forward_filter(model, oos_scaled, initial_posterior=alpha_last)
        alpha_last = alpha[-1].copy()

        if align:
            inverse = {v: k for k, v in mapping.items()}
            mapped_cols = np.zeros_like(alpha)
            for new_state, ref_state in inverse.items():
                mapped_cols[:, ref_state] = alpha[:, new_state]
            alpha_mapped = mapped_cols
        else:
            alpha_mapped = alpha

        block = pd.DataFrame(
            {
                "timestamp": oos.index,
                "fold": fold,
                "retrained": bool(retrained),
                "raw_filtered_state": np.argmax(alpha, axis=1),
                "filtered_state": np.argmax(alpha_mapped, axis=1),
                "state_probability": alpha_mapped.max(axis=1),
                "posterior_type": "filtered",
            }
        )
        top2 = np.partition(alpha_mapped, -2, axis=1)[:, -2] if alpha_mapped.shape[1] > 1 else alpha_mapped.max(axis=1)
        block["confidence"] = block["state_probability"].to_numpy()
        block["confidence_gap"] = block["confidence"].to_numpy() - top2
        for s in range(n_components):
            block[f"p_state_{s}"] = alpha_mapped[:, s]
        block["regime_label"] = [ref_labels.get(int(s), f"State {int(s)}")
                                 for s in block["filtered_state"]]
        block["regime_key"] = [ref_keys.get(int(s), "SIDEWAYS")
                               for s in block["filtered_state"]]

        # Explicit aliases so consumers never have to guess which column is the
        # answer: raw index, semantic name, top-1 probability, and the per-regime
        # posterior mass. `semantic_regime` is the anchored label; the p_* columns
        # are the *summed* posterior of every state carrying that semantic key,
        # because two states can legitimately share a key.
        block["raw_state"] = block["raw_filtered_state"].to_numpy()
        block["top_state"] = block["filtered_state"].to_numpy()
        block["semantic_regime"] = block["regime_key"].to_numpy()
        block["regime_probability"] = block["state_probability"].to_numpy()
        # Publish a column for every semantic key the interpreter can produce, not
        # just the four headline ones: otherwise a LOW_VOL/HIGH_VOL model leaves
        # unprinted posterior mass and the semantic block stops summing to one.
        published = list(SEMANTIC_REGIMES)
        for key in ALL_SEMANTIC_KEYS:
            if key not in published:
                published.append(key)
        for extra in sorted({str(v) for v in ref_keys.values()}):
            if extra not in published:
                published.append(extra)
        for semantic in published:
            members = [s for s in range(n_components) if ref_keys.get(int(s)) == semantic]
            if members:
                block[f"p_{semantic.lower()}"] = alpha_mapped[:, members].sum(axis=1)
            else:
                # No state currently carries this key: the honest posterior mass is 0.
                block[f"p_{semantic.lower()}"] = 0.0
        block["p_semantic_total"] = np.stack(
            [block[f"p_{s.lower()}"].to_numpy() for s in published], axis=1
        ).sum(axis=1)
        block["train_end"] = train.index[-1]
        block["n_train"] = int(len(train))

        for col in ("close",):
            if ohlcv is not None and col in ohlcv.columns:
                block[col] = ohlcv[col].astype("float64").reindex(oos.index).to_numpy()
        rows.append(block)

        leakage_checks.append({
            "fold": fold,
            **check_no_scaler_leakage(scaler, oos),
            "oos_start": str(oos.index[0]),
            "train_end": str(train.index[-1]),
        })

        t0 += step
        fold += 1

    if not rows:
        raise RuntimeError("Walk-forward produced no out-of-sample bars")

    predictions = pd.concat(rows, ignore_index=True)
    predictions = predictions.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    predictions = _attach_context(predictions, features, ohlcv, horizons)
    predictions["spell_length"] = _spell_lengths(predictions["filtered_state"].to_numpy())

    p_cols = [f"p_state_{s}" for s in range(n_components)]
    prob_sum_error = float(
        np.abs(predictions[p_cols].to_numpy(dtype="float64").sum(axis=1) - 1.0).max()
    ) if n_components else 0.0

    diagnostics = {
        "n_folds": fold,
        "n_oos_bars": int(len(predictions)),
        "n_components": n_components,
        "initial_train_size": initial_train_size,
        "initial_train_fraction_configured": (
            None if fraction is None else float(fraction)
        ),
        "initial_train_fraction_realised": round(initial_train_size / n, 6) if n else None,
        "minimum_train_bars": int(minimum_train_bars),
        "step": step,
        "retrain_every": retrain_every,
        "expanding": expanding,
        "align_states": align,
        "max_folds": max_folds,
        "n_init": wf_n_init,
        "elapsed_seconds": round(time.time() - started, 2),
        "scaler_leakage_detected": bool(any(c["leak"] for c in leakage_checks)),
        # The published posterior must be a proper distribution on every bar. Recorded
        # rather than asserted so a future refactor cannot quietly break it.
        "posterior_max_sum_error": prob_sum_error,
        "semantic_regimes_present": sorted(
            str(v) for v in predictions["semantic_regime"].dropna().unique()
        ),
        # Kept in full so the no-leakage claim can be audited from the saved output
        # rather than taken on trust from a single boolean.
        "leakage_checks": leakage_checks,
        "state_mapping": {str(f["fold"]): f["state_mapping"] for f in fold_records},
        "warm_start": bool(warm_start),
        "label_changes": label_changes,
        "reference_labels": ref_labels,
        "reference_keys": ref_keys,
        # Model-implied transition matrix of the final refit, expressed in anchored
        # (regime-comparable) state order. There is no single "the" transition matrix
        # in a refitting walk-forward, so this is labelled as what it is.
        "final_anchored_transmat": None if anchored_transmat is None else [
            [float(v) for v in row] for row in anchored_transmat
        ],
        "final_anchored_transmat_fold": last_retrain_fold,
    }

    if verbose:
        print(f"[walk-forward] {fold} folds, {len(predictions):,} OOS bars, "
              f"{diagnostics['elapsed_seconds']}s, scaler leakage="
              f"{diagnostics['scaler_leakage_detected']}")
        if label_changes:
            print(f"[walk-forward] {len(label_changes)} anchored-label change(s) after refits")

    return WalkForwardResult(predictions=predictions, folds=fold_records, diagnostics=diagnostics)


def _attach_context(
    predictions: pd.DataFrame,
    features: pd.DataFrame,
    ohlcv: Optional[pd.DataFrame],
    horizons: Mapping[str, int],
) -> pd.DataFrame:
    """Attach contemporaneous features and (strictly later) future outcomes.

    Future columns are computed from *prices* and are used for evaluation only - they
    are appended after the prediction is already fixed, and they are dropped by every
    downstream consumer of the live signal.
    """
    idx = pd.DatetimeIndex(predictions["timestamp"])
    out = predictions.copy()

    context_cols = [
        "log_return_15m", "realized_vol_1h", "realized_vol_3h", "realized_vol_6h",
        "realized_vol_annualized", "atr_percent", "adx", "rsi", "volume_zscore",
        "ema_slope", "close_position_in_range", "price_vs_ema_20", "return_1h",
    ]
    for col in context_cols:
        if col in features.columns:
            out[col] = features[col].astype("float64").reindex(idx).to_numpy()

    if ohlcv is not None and "close" in ohlcv.columns:
        close = ohlcv["close"].astype("float64").reindex(idx)
        out["close"] = close.to_numpy()
        log_close = np.log(close)
        for label, bars in horizons.items():
            bars = int(bars)
            fwd = log_close.shift(-bars) - log_close
            out[f"future_return_{label}"] = fwd.to_numpy()
            out[f"future_vol_{label}"] = (
                close.pct_change().rolling(bars, min_periods=max(2, bars // 2)).std(ddof=1)
                .shift(-bars + 1).to_numpy() * np.sqrt(bars)
            )
    return out


def _spell_lengths(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype="int64").ravel()
    out = np.zeros(len(states), dtype="float64")
    if len(states) == 0:
        return out
    start = 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[start]:
            out[start:i] = i - start
            start = i
    return out
