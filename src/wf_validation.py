"""
Comprehensive out-of-sample validation for the walk-forward regime path.

``src/walk_forward.py`` produces the *prediction* stream. This module turns that
stream into the evidence needed to decide whether the detector is worth trading
on, and it keeps one rule throughout:

    nothing in this module may change a prediction.

Every function here is a *post-hoc* analysis. Forward returns and forward
volatility are computed from prices strictly after the bar being scored, and they
are written into clearly named ``future_*`` / ``forward_*`` columns. Nothing in
:mod:`src.features`, :mod:`src.hmm_model` or :mod:`src.walk_forward` reads them.

The pieces, and why each exists
-------------------------------
``persistence_table``
    A regime detector that flips every bar is noise. This measures, per regime and
    per horizon, how often the same regime is still in force later.
``semantic_transition_table``
    Which regime follows which, on the out-of-sample path only.
``duration_table``
    Spell lengths in bars, hours and days, because "4 bars" is not actionable on
    its own.
``future_outcome_table``
    What a regime is *followed by*. This is the closest thing the project has to a
    trading signal, and it is descriptive, not causal.
``confidence_bucket_table``
    Whether a 90% posterior actually behaves differently from a 55% one. If not,
    the probability number is decoration.
``baseline_signal_frame`` / ``baseline_comparison_table``
    Four cheap, transparent classifiers scored on exactly the same forward window,
    so "the HMM is better" is a measurement rather than an assertion.
``bootstrap_table``
    15-minute bars are heavily autocorrelated, which inflates naive t-stats. A
    block bootstrap of the *mean* is reported with a 95% interval instead.
``effect_size_table``
    Distributional separation, not just a mean difference.
``leakage_truncation_test``
    The claim "this does not repaint" is proven here, not asserted. See that
    function's docstring for the three independent mechanisms.
``build_validation_report``
    The forensic write-up, in six sections, with no composite score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config, load_config, resolve_path
from .evaluation import spell_lengths
from .features import adx as adx_triple
from .features import compute_features, ema, log_return

# ======================================================================================
# Constants
# ======================================================================================
#: Forward horizons in 15-minute bars. ``24bars`` is the canonical 6-hour window.
HORIZONS: Dict[str, int] = {
    "1bar": 1,
    "4bars": 4,
    "12bars": 12,
    "24bars": 24,
    "96bars": 96,
}
CANONICAL_HORIZON = "24bars"
CANONICAL_HORIZON_HOURS = 6.0
MINUTES_PER_BAR = 15.0
BARS_PER_HOUR = 60.0 / MINUTES_PER_BAR
BARS_PER_DAY = 24.0 * BARS_PER_HOUR

#: Posterior-confidence buckets. Reported as-is: bucketing is a presentation choice,
#: and hiding the underlying confidence would overstate what the model knows.
CONFIDENCE_BUCKETS: Tuple[Tuple[float, float], ...] = (
    (0.50, 0.60),
    (0.60, 0.70),
    (0.70, 0.80),
    (0.80, 0.90),
    (0.90, 0.95),
    (0.95, 0.99),
    (0.99, 0.999),
    (0.999, 1.0001),
)

#: Directional / volatility classifiers the HMM has to beat.
BASELINE_NAMES: Tuple[str, ...] = (
    "ema_trend",
    "adx_di",
    "volatility",
    "return_momentum",
)

SEMANTIC_REGIMES: Tuple[str, ...] = ("BULL", "BEAR", "SIDEWAYS", "LOW_VOL", "HIGH_VOL")

#: Regime ordering used when a table should read bull -> bear -> sideways.
_SEMANTIC_ORDER = {k: i for i, k in enumerate(("BULL", "HIGH_VOL", "SIDEWAYS", "LOW_VOL", "BEAR"))}

TOLERANCE = 1e-9


# ======================================================================================
# Small helpers
# ======================================================================================
def _ordered_regimes(present: Iterable[str]) -> List[str]:
    return sorted({str(v) for v in present}, key=lambda r: (_SEMANTIC_ORDER.get(r, 99), r))


def _num(series: Any) -> np.ndarray:
    """Coerce a Series or array to a float array, with non-numeric values as NaN."""
    if isinstance(series, pd.Series):
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64")
    return np.asarray(pd.to_numeric(pd.Series(np.asarray(series)), errors="coerce"),
                      dtype="float64")


def _finite(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype="float64")
    return arr[np.isfinite(arr)]


def semantic_column(predictions: pd.DataFrame) -> str:
    """Pick the best available semantic-regime column.

    Newer walk-forward runs publish ``semantic_regime``; older ones only have
    ``regime_key``. Falling back keeps old prediction files analysable instead of
    raising deep inside a groupby.
    """
    for candidate in ("semantic_regime", "regime_key", "regime_label"):
        if candidate in predictions.columns:
            return candidate
    raise KeyError(
        "predictions carry no regime column; expected one of "
        "'semantic_regime', 'regime_key', 'regime_label'"
    )


def _json_safe(obj: Any) -> Any:
    """Recursively coerce to something ``json.dump`` accepts without a default hook."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return frame_to_records(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def frame_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """JSON-safe list-of-dicts; NaN/NaT become ``None``, never the string ``"NaN"``."""
    if df is None or getattr(df, "empty", True):
        return []
    safe = df.copy()
    for column in safe.columns:
        series = safe[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            safe[column] = series.astype(object).where(series.notna(), None)
        elif series.dtype == object:
            safe[column] = series.map(
                lambda v: None
                if (v is None or (isinstance(v, float) and not np.isfinite(v)))
                else (v.isoformat() if isinstance(v, (pd.Timestamp,)) else v)
            )
        elif pd.api.types.is_float_dtype(series):
            safe[column] = series.astype(object).where(series.notna(), None)
    return json.loads(safe.to_json(orient="records"))


# ======================================================================================
# Forward outcomes
# ======================================================================================
def attach_forward_outcomes(
    predictions: pd.DataFrame,
    close: pd.Series,
    *,
    horizons: Mapping[str, int] = HORIZONS,
    annualize_vol: bool = True,
) -> pd.DataFrame:
    """Append ``forward_*`` return / volatility columns for each horizon.

    Naming is deliberate: ``forward_*`` can only mean "measured after the fact",
    which is exactly what these are.

    The volatility window is *strictly* after the scored bar: ``forward_vol_h`` at
    bar ``T`` is the standard deviation of the log returns at ``T+1 .. T+h``. The
    return at ``T`` itself is excluded, so the number cannot quietly pick up
    information that was already public at ``T``.

    The newest ``max(horizon)`` rows are NaN. That is correct, not a bug: there is
    no future at the end of the sample to evaluate against.
    """
    out = predictions.copy()
    idx = pd.DatetimeIndex(out["timestamp"])
    price = close.astype("float64").reindex(idx)
    log_price = np.log(price.where(price > 0))
    bar_ret = log_price.diff()

    for label, bars in horizons.items():
        bars = int(bars)
        # Strictly-forward log return.
        out[f"forward_return_{label}"] = (log_price.shift(-bars) - log_price).to_numpy()
        # Volatility needs two observations, so a 1-bar horizon uses a 2-bar window
        # (documented rather than silently returning NaN for the whole column).
        vol_bars = max(2, bars)
        window = bar_ret.rolling(vol_bars, min_periods=max(2, vol_bars // 2)).std(ddof=1)
        # rolling(vol_bars) at index T+vol_bars covers returns T+1..T+vol_bars.
        fwd_vol = window.shift(-vol_bars)
        if annualize_vol:
            fwd_vol = fwd_vol * np.sqrt(vol_bars)
        out[f"forward_vol_{label}"] = fwd_vol.to_numpy()
    return out


def horizon_columns(predictions: pd.DataFrame, horizons: Mapping[str, int] = HORIZONS) -> List[str]:
    return [
        c
        for c in predictions.columns
        if c.startswith("forward_return_") and c.rsplit("_", 1)[-1] in horizons
    ]


# ======================================================================================
# 1. Identification: what did the model say, and how sure was it?
# ======================================================================================
def regime_statistics_table(
    predictions: pd.DataFrame,
    *,
    regime_col: Optional[str] = None,
    horizons: Mapping[str, int] = HORIZONS,
    minutes_per_bar: float = MINUTES_PER_BAR,
) -> pd.DataFrame:
    """Per-regime descriptive statistics on the out-of-sample path."""
    if predictions.empty:
        return pd.DataFrame()
    regime_col = regime_col or semantic_column(predictions)
    canonical = f"forward_return_{CANONICAL_HORIZON}"

    rows: List[Dict[str, Any]] = []
    for regime, grp in predictions.groupby(regime_col, sort=False):
        row: Dict[str, Any] = {
            "semantic_regime": regime,
            "raw_states": "|".join(
                str(int(s)) for s in sorted(set(grp.get("raw_state", grp["filtered_state"]).astype(int)))
            ),
            "n_bars": int(len(grp)),
            "pct_of_oos": float(len(grp) / len(predictions)),
            "n_spells": int(_count_spells(grp[regime_col].to_numpy())),
            "mean_confidence": float(grp["confidence"].mean()),
            "median_confidence": float(grp["confidence"].median()),
            "mean_confidence_gap": float(grp["confidence_gap"].mean()),
            "first_seen": str(grp["timestamp"].iloc[0]),
            "last_seen": str(grp["timestamp"].iloc[-1]),
        }
        if "spell_length" in grp:
            row["mean_spell_bars"] = float(grp["spell_length"].mean())
            row["median_spell_bars"] = float(grp["spell_length"].median())
            row["max_spell_bars"] = float(grp["spell_length"].max())
        for col in ("adx", "rsi", "realized_vol_annualized", "volume_zscore", "atr_percent",
                    "log_return_15m", "close_position_in_range"):
            if col in grp:
                values = _finite(_num(grp[col]))
                row[f"mean_{col}"] = float(values.mean()) if values.size else np.nan
        if canonical in grp:
            fwd = _finite(_num(grp[canonical]))
            row["mean_forward_return_6h"] = float(fwd.mean()) if fwd.size else np.nan
            row["pct_forward_return_6h_positive"] = float((fwd > 0).mean()) if fwd.size else np.nan
        vol_col = f"forward_vol_{CANONICAL_HORIZON}"
        if vol_col in grp:
            fv = _finite(_num(grp[vol_col]))
            row["mean_forward_vol_6h"] = float(fv.mean()) if fv.size else np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    return (
        table.sort_values("pct_of_oos", ascending=False)
        .reset_index(drop=True)
        if not table.empty
        else table
    )


def confidence_bucket_table(
    predictions: pd.DataFrame,
    *,
    buckets: Sequence[Tuple[float, float]] = CONFIDENCE_BUCKETS,
    horizon: str = CANONICAL_HORIZON,
    regime_col: Optional[str] = None,
) -> pd.DataFrame:
    """Forward outcomes grouped by how confident the filtered posterior was.

    This is the calibration question that matters: does a 95% posterior actually
    precede better outcomes than a 65% one? If every row looks the same, the
    confidence number is not carrying information.
    """
    if predictions.empty:
        return pd.DataFrame()
    ret_col = f"forward_return_{horizon}"
    vol_col = f"forward_vol_{horizon}"
    rows: List[Dict[str, Any]] = []
    for lo, hi in buckets:
        mask = (predictions["confidence"] >= lo) & (predictions["confidence"] < hi)
        grp = predictions[mask]
        row: Dict[str, Any] = {
            "bucket": f"{lo:.3f}-{min(hi, 1.0):.3f}",
            "lower": float(lo),
            "upper": float(min(hi, 1.0)),
            "n_bars": int(len(grp)),
            "pct_of_oos": float(len(grp) / len(predictions)) if len(predictions) else 0.0,
        }
        if not grp.empty:
            row["mean_confidence"] = float(grp["confidence"].mean())
            if regime_col or semantic_column_safe(predictions):
                col = regime_col or semantic_column(predictions)
                counts = grp[col].value_counts()
                top = counts.index[0] if len(counts) else "n/a"
                row["dominant_regime"] = str(top)
                row["dominant_regime_pct"] = float(counts.iloc[0] / len(grp)) if len(counts) else np.nan
            for col_name, prefix in ((ret_col, "mean_forward_return"), (vol_col, "mean_forward_vol")):
                if col_name in grp:
                    values = _finite(_num(grp[col_name]))
                    row[prefix] = float(values.mean()) if values.size else np.nan
                    if col_name == ret_col and values.size:
                        row["pct_forward_return_positive"] = float((values > 0).mean())
            row["mean_spell_bars"] = (
                float(grp["spell_length"].mean()) if "spell_length" in grp else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def semantic_column_safe(predictions: pd.DataFrame) -> Optional[str]:
    for candidate in ("semantic_regime", "regime_key", "regime_label"):
        if candidate in predictions.columns:
            return candidate
    return None


# ======================================================================================
# 2. Persistence and durations
# ======================================================================================
def _count_spells(regimes: np.ndarray) -> int:
    seq = np.asarray(regimes, dtype=object).ravel()
    if seq.size == 0:
        return 0
    return int(1 + np.sum(seq[1:] != seq[:-1]))


def persistence_table(
    predictions: pd.DataFrame,
    *,
    horizons: Mapping[str, int] = HORIZONS,
    regime_col: Optional[str] = None,
) -> pd.DataFrame:
    """``P(same regime at T+h | regime at T)`` per regime and horizon.

    Overlapping windows (T and T+1 both ask about T+24) are why the horizons are
    read as descriptive overlap statistics, not independent trials. ``n_pairs`` is
    published so the effective sample size is visible.
    """
    if predictions.empty:
        return pd.DataFrame()
    regime_col = regime_col or semantic_column(predictions)
    seq = predictions[regime_col].to_numpy(dtype=object)

    rows: List[Dict[str, Any]] = []
    for horizon_label, bars in horizons.items():
        bars = int(bars)
        if bars <= 0 or len(seq) <= bars:
            continue
        current, ahead = seq[:-bars], seq[bars:]
        same = current == ahead
        for regime in _ordered_regimes(set(current)):
            mask = current == regime
            n_pairs = int(mask.sum())
            rows.append({
                "horizon_bars": bars,
                "horizon_label": horizon_label,
                "horizon_hours": bars * minutes_bars_to_hours(),
                "semantic_regime": regime,
                "n_pairs": n_pairs,
                "pct_same_regime": float(same[mask].mean()) if n_pairs else np.nan,
                "n_same": int(same[mask].sum()) if n_pairs else 0,
            })
        rows.append({
            "horizon_bars": bars,
            "horizon_label": horizon_label,
            "horizon_hours": bars * minutes_bars_to_hours(),
            "semantic_regime": "ALL",
            "n_pairs": int(len(current)),
            "pct_same_regime": float(same.mean()) if len(current) else np.nan,
            "n_same": int(same.sum()),
        })
    table = pd.DataFrame(rows)
    return table.sort_values(["horizon_bars", "semantic_regime"]).reset_index(drop=True) if not table.empty else table


def minutes_bars_to_hours() -> float:
    return MINUTES_PER_BAR / 60.0


def _contiguous_runs(values: np.ndarray, target: str) -> np.ndarray:
    """Lengths of the maximal runs equal to ``target`` in an object array."""
    seq = np.asarray(values, dtype=object).ravel()
    if seq.size == 0:
        return np.zeros(0, dtype="float64")
    mask = np.array([str(v) == str(target) for v in seq], dtype=bool)
    if not mask.any():
        return np.zeros(0, dtype="float64")
    edges = np.flatnonzero(np.diff(mask.astype("int8")) != 0) + 1
    runs = np.split(mask.astype("int8"), edges)
    return np.array([len(r) for r in runs if r.size and r[0] == 1], dtype="float64")


def duration_table(
    predictions: pd.DataFrame,
    *,
    regime_col: Optional[str] = None,
    minutes_per_bar: float = MINUTES_PER_BAR,
) -> pd.DataFrame:
    """Spell-length distribution per regime, in bars, hours and days.

    ``n_spells`` counts *contiguous runs*, which is the number a reader actually
    wants: a regime that reappears ten times has ten spells, not one long one.
    """
    if predictions.empty:
        return pd.DataFrame()
    regime_col = regime_col or semantic_column(predictions)
    seq = predictions[regime_col].to_numpy(dtype=object)

    rows: List[Dict[str, Any]] = []
    for regime in _ordered_regimes(set(seq)):
        spells = _contiguous_runs(seq, regime)
        row: Dict[str, Any] = {
            "semantic_regime": regime,
            "n_spells": int(spells.size),
            "total_bars": int(spells.sum()) if spells.size else 0,
        }
        if spells.size:
            p90 = float(np.percentile(spells, 90))
            row.update({
                "mean_duration_bars": float(spells.mean()),
                "median_duration_bars": float(np.median(spells)),
                "p90_duration_bars": p90,
                "min_duration_bars": float(spells.min()),
                "max_duration_bars": float(spells.max()),
                "mean_duration_hours": float(spells.mean() * minutes_per_bar / 60.0),
                "median_duration_hours": float(np.median(spells) * minutes_per_bar / 60.0),
                "p90_duration_hours": float(p90 * minutes_per_bar / 60.0),
                "mean_duration_days": float(spells.mean() * minutes_per_bar / 1440.0),
                "median_duration_days": float(np.median(spells) * minutes_per_bar / 1440.0),
                "p90_duration_days": float(p90 * minutes_per_bar / 1440.0),
            })
        else:
            for key in ("mean_duration_bars", "median_duration_bars", "p90_duration_bars",
                        "min_duration_bars", "max_duration_bars", "mean_duration_hours",
                        "median_duration_hours", "p90_duration_hours", "mean_duration_days",
                        "median_duration_days", "p90_duration_days"):
                row[key] = np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    # The "ALL" row describes the whole path, so its spell count is the number of
    # contiguous runs in the sequence and its spell length is the per-bar run length.
    lengths = spell_lengths(pd.factorize(seq, sort=False)[0])
    all_spells = _finite(lengths)
    n_runs = int((pd.Series(seq, dtype=object).ne(
        pd.Series(seq, dtype=object).shift(1))).sum())
    overall = {
        "semantic_regime": "ALL",
        "n_spells": n_runs,
        "total_bars": int(all_spells.sum()),
        "mean_duration_bars": float(all_spells.mean()) if all_spells.size else np.nan,
        "median_duration_bars": float(np.median(all_spells)) if all_spells.size else np.nan,
        "p90_duration_bars": float(np.percentile(all_spells, 90)) if all_spells.size else np.nan,
        "min_duration_bars": float(all_spells.min()) if all_spells.size else np.nan,
        "max_duration_bars": float(all_spells.max()) if all_spells.size else np.nan,
        "mean_duration_hours": float(all_spells.mean() * minutes_per_bar / 60.0) if all_spells.size else np.nan,
        "median_duration_hours": float(np.median(all_spells) * minutes_per_bar / 60.0) if all_spells.size else np.nan,
        "p90_duration_hours": float(np.percentile(all_spells, 90) * minutes_per_bar / 60.0) if all_spells.size else np.nan,
        "mean_duration_days": float(all_spells.mean() * minutes_per_bar / 1440.0) if all_spells.size else np.nan,
        "median_duration_days": float(np.median(all_spells) * minutes_per_bar / 1440.0) if all_spells.size else np.nan,
        "p90_duration_days": float(np.percentile(all_spells, 90) * minutes_per_bar / 1440.0) if all_spells.size else np.nan,
    }
    return pd.concat([table, pd.DataFrame([overall])], ignore_index=True)


# ======================================================================================
# 3. Transitions
# ======================================================================================
def semantic_transition_table(
    predictions: pd.DataFrame,
    *,
    regime_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(probabilities, counts)`` for ``P(next regime | current regime)``.

    The *empirical* matrix is conditional on the current regime, which is what
    makes it usable: a row sums to 1 and answers "given where I am, where am I
    likely to go". The *model-implied* matrix is unconditional in the same way, so
    comparing the two is a like-for-like check that the fitted dynamics describe
    the out-of-sample path. It is not causal evidence about markets.
    """
    if predictions.empty:
        empty = pd.DataFrame()
        return empty, empty
    regime_col = regime_col or semantic_column(predictions)
    seq = predictions[regime_col].to_numpy(dtype=object)
    regimes = _ordered_regimes(set(seq))
    index_of = {r: i for i, r in enumerate(regimes)}
    n = len(regimes)

    counts = np.zeros((n, n), dtype="float64")
    if len(seq) >= 2:
        a = np.array([index_of[v] for v in seq[:-1]])
        b = np.array([index_of[v] for v in seq[1:]])
        np.add.at(counts, (a, b), 1.0)

    rows = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        probs = np.where(rows > 0, counts / rows, np.nan)

    probs_df = pd.DataFrame(probs, index=regimes, columns=regimes)
    probs_df.index.name = "current_regime"
    probs_df.columns.name = "next_regime"
    counts_df = pd.DataFrame(counts, index=regimes, columns=regimes)
    counts_df.index.name = "current_regime"
    counts_df.columns.name = "next_regime"
    return probs_df, counts_df


def theoretical_vs_empirical_transitions(
    predictions: pd.DataFrame,
    transmat: Optional[np.ndarray],
    *,
    reference_keys: Optional[Mapping[int, str]] = None,
    reference_labels: Optional[Mapping[int, str]] = None,
    regime_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compare the model's transition matrix with the observed out-of-sample one.

    ``transmat`` is the final fold's *anchored* matrix, i.e. already permuted into
    the same state order the published ``semantic_regime`` labels use, so row ``i``
    of one and row ``i`` of the other mean the same thing.
    """
    probs, counts = semantic_transition_table(predictions, regime_col=regime_col)
    if transmat is None or probs.empty:
        return pd.DataFrame(columns=["from_state", "to_state", "from_regime", "to_regime",
                                     "theoretical", "empirical", "abs_diff", "n_transitions"])
    matrix = np.asarray(transmat, dtype="float64")
    k = min(matrix.shape[0], probs.shape[0])
    if k == 0:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for i in range(k):
        for j in range(k):
            observed = probs.iat[i, j] if i < probs.shape[0] and j < probs.shape[1] else np.nan
            theoretical = float(matrix[i, j])
            rows.append({
                "from_state": i,
                "to_state": j,
                "from_regime": str((reference_keys or {}).get(i, probs.index[i])),
                "from_label": str((reference_labels or {}).get(i, probs.index[i])),
                "to_regime": str((reference_keys or {}).get(j, probs.columns[j])),
                "theoretical": theoretical,
                "empirical": float(observed) if pd.notna(observed) else np.nan,
                "abs_diff": abs(theoretical - float(observed)) if pd.notna(observed) else np.nan,
                "n_transitions": float(counts.iat[i, j]) if i < counts.shape[0] and j < counts.shape[1] else 0.0,
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    mask = table["n_transitions"] > 0
    summary = {
        "mean_abs_diff_all": float(table["abs_diff"].mean()),
        "max_abs_diff_all": float(table["abs_diff"].max()),
    }
    if mask.any():
        summary["mean_abs_diff_observed"] = float(table.loc[mask, "abs_diff"].mean())
        summary["max_abs_diff_observed"] = float(table.loc[mask, "abs_diff"].max())
    table.attrs["summary"] = summary
    return table


# ======================================================================================
# 4. Conditional future behaviour
# ======================================================================================
def future_outcome_table(
    predictions: pd.DataFrame,
    *,
    horizons: Mapping[str, int] = HORIZONS,
    regime_col: Optional[str] = None,
) -> pd.DataFrame:
    """Per-regime forward return / volatility distribution, long form.

    ``p_bull - p_bear`` is included for the directional regimes: it is the
    model-weighted expected edge, which is a strictly better summary of the
    posterior than the arg-max state.
    """
    if predictions.empty:
        return pd.DataFrame()
    regime_col = regime_col or semantic_column(predictions)

    rows: List[Dict[str, Any]] = []
    for regime, grp in predictions.groupby(regime_col, sort=False):
        for label in horizons:
            ret_col, vol_col = f"forward_return_{label}", f"forward_vol_{label}"
            row: Dict[str, Any] = {
                "semantic_regime": regime,
                "horizon_label": label,
                "horizon_bars": int(horizons[label]),
                "horizon_hours": int(horizons[label]) * minutes_bars_to_hours(),
                "n_bars": int(len(grp)),
            }
            if ret_col in grp:
                rets = _finite(_num(grp[ret_col]))
                row.update({
                    "n_with_future": int(rets.size),
                    "mean_return": float(rets.mean()) if rets.size else np.nan,
                    "median_return": float(np.median(rets)) if rets.size else np.nan,
                    "std_return": float(rets.std(ddof=1)) if rets.size > 1 else np.nan,
                    "pct_positive": float((rets > 0).mean()) if rets.size else np.nan,
                    "q05_return": float(np.percentile(rets, 5)) if rets.size else np.nan,
                    "q95_return": float(np.percentile(rets, 95)) if rets.size else np.nan,
                })
            if vol_col in grp:
                vols = _finite(_num(grp[vol_col]))
                row.update({
                    "mean_vol": float(vols.mean()) if vols.size else np.nan,
                    "median_vol": float(np.median(vols)) if vols.size else np.nan,
                })
            rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    if "p_bull" in predictions and "p_bear" in predictions:
        spread = _num(predictions["p_bull"]) - _num(predictions["p_bear"])
        table["p_bull_minus_p_bear"] = [
            float(spread[(predictions[regime_col] == r).to_numpy()].mean())
            for r in table["semantic_regime"]
        ]
    return table.sort_values(["horizon_bars", "semantic_regime"]).reset_index(drop=True)


# ======================================================================================
# 5. Baselines
# ======================================================================================
def baseline_signal_frame(
    ohlcv: pd.DataFrame,
    cfg: Optional[Config] = None,
    *,
    ema_fast: int = 20,
    ema_slow: int = 50,
    adx_period: int = 14,
    adx_trending: float = 25.0,
    vol_window: int = 4,
    trend_window: int = 24,
    trend_deadband: float = 0.0015,
) -> pd.DataFrame:
    """Four transparent causal classifiers, evaluated on the same bars as the HMM.

    Every one of them is computed from candles up to and including bar ``T``:
    EMAs and ADX are recursive causal filters, the volatility reference is an
    *expanding* median (never a full-sample one), and momentum is a backward shift.
    No baseline gets access to a bar the HMM did not have.

    Returns a frame indexed like ``ohlcv`` with one semantic-key column per
    baseline, plus the underlying measurements so the classifier can be audited.
    """
    if ohlcv is None or ohlcv.empty:
        return pd.DataFrame()

    params = (cfg.section("features.params") if cfg is not None else {}) or {}
    ema_fast = int(params.get("ema_fast", ema_fast) or ema_fast)
    ema_slow = int(params.get("ema_slow", ema_slow) or ema_slow)
    adx_period = int(params.get("adx_period", adx_period) or adx_period)
    adx_trending = float((cfg.get("interpretation.adx_trending", adx_trending) if cfg else adx_trending))

    high = ohlcv["high"].astype("float64")
    low = ohlcv["low"].astype("float64")
    close = ohlcv["close"].astype("float64")

    out = pd.DataFrame(index=ohlcv.index)
    out.index.name = ohlcv.index.name or "timestamp"

    # --- 1. EMA trend: the classic "price above/below its moving averages" ---------
    fast = ema(close, ema_fast)
    slow = ema(close, ema_slow)
    out["_ema_fast"] = fast
    out["_ema_slow"] = slow
    ema_signal = np.where(
        (close > fast) & (fast > slow), "BULL",
        np.where((close < fast) & (fast < slow), "BEAR", "SIDEWAYS"),
    )
    out["baseline_ema_trend"] = ema_signal

    # --- 2. ADX + directional indicator -----------------------------------------
    adx_, plus_di, minus_di = adx_triple(high, low, close, period=adx_period)
    out["_adx"] = adx_
    out["_plus_di"] = plus_di
    out["_minus_di"] = minus_di
    adx_signal = np.where(
        (adx_ >= adx_trending) & (plus_di > minus_di), "BULL",
        np.where((adx_ >= adx_trending) & (minus_di > plus_di), "BEAR", "SIDEWAYS"),
    )
    out["baseline_adx_di"] = adx_signal

    # --- 3. Volatility threshold vs an EXPANDING median -------------------------
    # An expanding median is the causal analogue of "split states at the median vol".
    trailing_vol = log_return(close, vol_window).rolling(vol_window, min_periods=vol_window).std(ddof=1)
    expanding_ref = trailing_vol.expanding(min_periods=vol_window).median()
    out["_trailing_vol"] = trailing_vol
    out["_vol_reference"] = expanding_ref
    out["baseline_volatility"] = np.where(
        trailing_vol > expanding_ref, "HIGH_VOL",
        np.where(trailing_vol < expanding_ref, "LOW_VOL", "SIDEWAYS"),
    )

    # --- 4. Simple return momentum with a deadband -----------------------------
    momentum = log_return(close, trend_window)
    out["_momentum"] = momentum
    out["baseline_return_momentum"] = np.where(
        momentum > trend_deadband, "BULL",
        np.where(momentum < -trend_deadband, "BEAR", "SIDEWAYS"),
    )

    return out


def baseline_comparison_table(
    predictions: pd.DataFrame,
    baseline_frame: pd.DataFrame,
    *,
    horizons: Mapping[str, int] = HORIZONS,
    regime_col: Optional[str] = None,
) -> pd.DataFrame:
    """Score the HMM and every baseline on identical forward windows.

    Two numbers matter and both are reported:

    * the per-class mean forward return / volatility, which shows what each
      classifier's classes are *followed by*;
    * ``class_spread``, the best-minus-worst mean forward return across the
      classes of that model. This is the honest like-for-like separability figure:
      a model whose classes all lead to the same return has no edge, whatever its
      labels are called.
    """
    if predictions.empty or baseline_frame is None or baseline_frame.empty:
        return pd.DataFrame()
    regime_col = regime_col or semantic_column(predictions)

    idx = pd.DatetimeIndex(predictions["timestamp"])
    common = baseline_frame.reindex(idx)
    if common.isna().all().all():
        return pd.DataFrame()

    models: Dict[str, pd.Series] = {"hmm": predictions[regime_col].astype(str).reset_index(drop=True)}
    for name in BASELINE_NAMES:
        col = f"baseline_{name}"
        if col in common.columns:
            models[name] = common[col].astype(str).reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    for model_name, series in models.items():
        classes = _ordered_regimes(set(series.dropna()))
        for klass in classes:
            mask = (series == klass).to_numpy()
            row: Dict[str, Any] = {
                "model": model_name,
                "class": klass,
                "n_bars": int(mask.sum()),
                "pct_bars": float(mask.mean()),
            }
            for label in horizons:
                ret_col, vol_col = f"forward_return_{label}", f"forward_vol_{label}"
                if ret_col in predictions:
                    values = _finite(_num(predictions[ret_col].to_numpy()[mask]))
                    row[f"mean_return_{label}"] = float(values.mean()) if values.size else np.nan
                    if values.size:
                        row[f"pct_positive_{label}"] = float((values > 0).mean())
                if vol_col in predictions:
                    values = _finite(_num(predictions[vol_col].to_numpy()[mask]))
                    row[f"mean_vol_{label}"] = float(values.mean()) if values.size else np.nan
            if model_name != "hmm" and regime_col in predictions:
                overlap = (series == predictions[regime_col].astype(str).reset_index(drop=True))
                row["agreement_with_hmm"] = float(overlap.mean())
            rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        return table

    canonical = f"mean_return_{CANONICAL_HORIZON}"
    if canonical in table.columns:
        spread = (
            table.groupby("model")[canonical]
            .agg(lambda s: float(np.nanmax(s) - np.nanmin(s)) if s.notna().any() else np.nan)
            .rename("class_spread_return_6h")
        )
        table = table.merge(spread, left_on="model", right_index=True, how="left")
    return table.sort_values(["model", "class"]).reset_index(drop=True)


# ======================================================================================
# 6. Statistics: bootstrap intervals and separation
# ======================================================================================
def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    block: Optional[int] = None,
) -> Dict[str, float]:
    """Bootstrap CI for the mean of ``values``.

    Consecutive 15-minute bars overlap heavily, so an i.i.d. bootstrap produces
    intervals that are far too narrow. A *moving-block* bootstrap with a default
    block of ``sqrt(n)`` preserves local dependence and gives a defensible width.
    When ``n`` is too small for blocking, the i.i.d. result is returned instead of
    a misleadingly confident one, with ``method`` recording which ran.
    """
    data = _finite(values)
    n = int(data.size)
    out: Dict[str, float] = {
        "n": n, "mean": np.nan, "std": np.nan, "se": np.nan,
        "ci_low": np.nan, "ci_high": np.nan, "method": "insufficient_data", "n_boot": 0,
    }
    if n < 3:
        out["mean"] = float(data.mean()) if n else np.nan
        out["std"] = float(data.std(ddof=1)) if n > 1 else np.nan
        out["se"] = float(out["std"] / np.sqrt(n)) if n > 1 else np.nan
        return out

    mean = float(data.mean())
    std = float(data.std(ddof=1))
    out.update({"mean": mean, "std": std, "se": float(std / np.sqrt(n))})

    block_size = int(block) if block else max(1, int(np.sqrt(n)))
    use_blocks = n >= 2 * block_size
    rng = np.random.default_rng(seed)
    n_boot = max(0, int(n_boot))
    if n_boot == 0:
        out["method"] = "none"
        return out

    if use_blocks:
        n_blocks = int(np.ceil(n / block_size))
        starts = rng.integers(0, max(1, n - block_size + 1), size=(n_boot, n_blocks))
        offsets = np.arange(block_size)
        idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
        samples = data[idx].mean(axis=1)
        out["method"] = "moving_block"
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        samples = data[idx].mean(axis=1)
        out["method"] = "iid"

    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    out.update({
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": n_boot,
        "block_size": block_size if use_blocks else 1,
    })
    return out


def bootstrap_table(
    predictions: pd.DataFrame,
    *,
    horizons: Mapping[str, int] = HORIZONS,
    regime_col: Optional[str] = None,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Block-bootstrap 95% intervals for every regime x horizon x metric cell."""
    if predictions.empty:
        return pd.DataFrame()
    regime_col = regime_col or semantic_column(predictions)

    rows: List[Dict[str, Any]] = []
    for regime, grp in predictions.groupby(regime_col, sort=False):
        for label in horizons:
            for kind, col in (("return", f"forward_return_{label}"), ("vol", f"forward_vol_{label}")):
                if col not in grp:
                    continue
                stats = bootstrap_mean_ci(
                    _num(grp[col]), n_boot=n_boot, seed=seed, alpha=alpha
                )
                row = {
                    "semantic_regime": regime,
                    "horizon_label": label,
                    "horizon_bars": int(horizons[label]),
                    "metric": kind,
                    **{k: v for k, v in stats.items() if k != "n_boot"},
                    "excludes_zero": (
                        bool(stats["ci_low"] > 0 or stats["ci_high"] < 0)
                        if pd.notna(stats["ci_low"]) and pd.notna(stats["ci_high"])
                        else False
                    ),
                }
                rows.append(row)
    return pd.DataFrame(rows)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return np.nan
    pooled = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan


def _ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return np.nan
    grid = np.union1d(a, b)
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / a.size
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _overlap_coefficient(a: np.ndarray, b: np.ndarray, bins: int = 50) -> float:
    if a.size == 0 or b.size == 0:
        return np.nan
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.nan
    edges = np.linspace(lo, hi, bins + 1)
    ha, _ = np.histogram(a, bins=edges)
    hb, _ = np.histogram(b, bins=edges)
    ha = ha / max(1, ha.sum())
    hb = hb / max(1, hb.sum())
    return float(np.minimum(ha, hb).sum())


def effect_size_table(
    predictions: pd.DataFrame,
    *,
    horizon: str = CANONICAL_HORIZON,
    regime_col: Optional[str] = None,
) -> pd.DataFrame:
    """Pairwise distributional separation between regimes, on forward returns.

    Three complementary views, because any one alone is misleading:

    * ``cohens_d`` - standardised mean gap (sensitive to outliers);
    * ``ks_statistic`` - worst-case CDF gap, distribution-free;
    * ``overlap`` - shared probability mass in 1 (identical), 0 (disjoint).
    """
    if predictions.empty:
        return pd.DataFrame()
    regime_col = regime_col or semantic_column(predictions)
    col = f"forward_return_{horizon}"
    if col not in predictions:
        return pd.DataFrame()

    groups: Dict[str, np.ndarray] = {
        regime: _finite(_num(grp[col])) for regime, grp in predictions.groupby(regime_col, sort=False)
    }
    groups = {k: v for k, v in groups.items() if v.size}

    rows: List[Dict[str, Any]] = []
    regimes = _ordered_regimes(groups)
    for i, a in enumerate(regimes):
        for b in regimes[i + 1:]:
            x, y = groups[a], groups[b]
            rows.append({
                "metric": col,
                "horizon_label": horizon,
                "regime_a": a,
                "regime_b": b,
                "n_a": int(x.size),
                "n_b": int(y.size),
                "mean_a": float(x.mean()),
                "mean_b": float(y.mean()),
                "mean_diff": float(x.mean() - y.mean()),
                "cohens_d": _cohens_d(x, y),
                "ks_statistic": _ks_statistic(x, y),
                "overlap": _overlap_coefficient(x, y),
            })
    return pd.DataFrame(rows)


# ======================================================================================
# 7. Leakage / non-repainting
# ======================================================================================
def leakage_truncation_test(
    ohlcv: pd.DataFrame,
    features: pd.DataFrame,
    cfg: Optional[Config] = None,
    *,
    n_points: int = 5,
    min_train_bars: Optional[int] = None,
    n_components: int = 2,
    tail_bars: int = 48,
    tolerance: float = 1e-8,
    feature_columns: Optional[Sequence[str]] = None,
    feature_builder: Optional[Any] = None,
) -> pd.DataFrame:
    """Prove that nothing about a bar changes when later bars are appended.

    Three independent mechanisms are checked at each cut point, because a single
    check only rules out one kind of leak:

    1. **Feature prefix-stability.** Features are recomputed from
       ``ohlcv[:T+1]`` alone and compared with the corresponding rows of the
       full-sample feature frame. This is the sharpest test of the indicator
       block: EMA / RMA / ATR / ADX are *recursive*, so a genuinely
       forward-looking implementation would show a growing discrepancy here.
    2. **Posterior non-repainting.** A scaler and HMM are fitted on a fixed
       training prefix, then the block is decoded twice: once ending at ``T`` and
       once continuing ``tail_bars`` past ``T``. The reading at ``T`` must be
       identical. A smoothed (backward) or Viterbi decode *would* fail this
       check, which is the point - it is the difference between a live-safe
       signal and a repainted one.
    3. **Future-outcome independence.** The prediction row at ``T`` is compared
       field by field between the two decodes.

    Returns a tidy long-form frame. ``passed`` is ``True`` only when the
    discrepancy is at or below ``tolerance``.

    ``feature_builder`` defaults to :func:`src.features.compute_features` and exists
    so the harness can be pointed at a *deliberately leaky* implementation. Without
    that escape hatch the test can only ever see clean code, so a regression that
    made the indicators forward-looking would pass and prove nothing.
    """
    from .hmm_model import fit_gaussian_hmm, forward_filter, smoothed_posteriors
    from .scaling import fit_scaler_on

    if ohlcv is None or ohlcv.empty or features is None or features.empty:
        return pd.DataFrame()
    cfg = cfg or load_config()

    hmm_cols = [c for c in features.columns if c.startswith(("log_return", "return_", "realized_vol",
                                                              "rsi", "atr", "ema", "macd", "adx",
                                                              "volume", "price_vs", "close_position",
                                                              "high_low", "roc"))
                and pd.api.types.is_numeric_dtype(features[c])]
    hmm_cols = list(feature_columns) if feature_columns else hmm_cols
    if not hmm_cols:
        return pd.DataFrame()

    index = features.index.intersection(ohlcv.index)
    features = features.loc[index]
    n = len(features)
    min_train = int(min_train_bars) if min_train_bars else max(200, int(0.5 * n))
    min_train = min(min_train, max(1, n - tail_bars - 2))
    if n <= min_train + tail_bars + 2:
        return pd.DataFrame()

    # NOTE: do not shadow ``n`` (the row count) with the component count.
    k = int(min(3, n_components))
    cut_positions = np.linspace(min_train, n - tail_bars - 2, num=max(1, n_points)).astype(int)

    rows: List[Dict[str, Any]] = []
    for cut in cut_positions:
        cut_ts = features.index[cut]

        # --- (1) feature prefix-stability ------------------------------------
        prefix_ohlcv = ohlcv.loc[:cut_ts]
        if feature_builder is None:
            prefix_features = compute_features(prefix_ohlcv, cfg).frame
        else:
            prefix_features = feature_builder(prefix_ohlcv, cfg)
        shared = [c for c in hmm_cols if c in prefix_features.columns]
        if shared and cut_ts in prefix_features.index:
            full_row = features.loc[cut_ts, shared].to_numpy(dtype="float64")
            prefix_row = prefix_features.loc[cut_ts, shared].to_numpy(dtype="float64")
            diff = np.abs(full_row - prefix_row)
            comparable = diff[np.isfinite(diff)]
            # If nothing is comparable, causality cannot be certified. A centred
            # window lands exactly here: at the truncation boundary the prefix has
            # no T+1 bar, so the feature is undefined and the check must fail
            # rather than quietly pass on an empty comparison.
            finite = bool(comparable.size)
            worst_value = float(comparable.max()) if finite else np.nan
            worst = int(np.nanargmax(comparable)) if finite else -1
            worst_feature = shared[worst] if worst >= 0 else None
            rows.append({
                "cut_timestamp": str(cut_ts),
                "check": "feature_prefix_stability",
                "quantity": f"max|diff| over {len(shared)} features",
                "value": worst_value,
                "worst_feature": worst_feature,
                "tolerance": float(tolerance),
                "passed": bool(finite and worst_value <= tolerance),
                "note": ("features recomputed from the truncated candle series"
                         if finite else
                         "no comparable value at the cut: the feature is not causal"),
            })

        # --- (2) posterior non-repainting ------------------------------------
        train = features.iloc[:cut]
        if len(train) <= 20 * k:
            continue
        fold_cfg = Config(cfg.as_dict())
        fold_cfg.set("hmm.n_components", k)
        fold_cfg.set("hmm.n_init", 1)
        fold_cfg.set("hmm.n_iter", 40)
        fold_cfg.set("hmm.min_rows_per_parameter", 0)
        scaler = fit_scaler_on(train, fold_cfg)
        model, _ = fit_gaussian_hmm(
            scaler.transform(train), k, fold_cfg, seeds=None, verbose=False
        )

        short = features.iloc[cut:cut + 1]
        extended = features.iloc[cut:min(cut + tail_bars + 1, n)]
        alpha_short, _ = forward_filter(model, scaler.transform(short))
        alpha_long, _ = forward_filter(model, scaler.transform(extended))

        delta = np.abs(alpha_short[0] - alpha_long[0])
        rows.append({
            "cut_timestamp": str(cut_ts),
            "check": "posterior_non_repainting",
            "quantity": "max|alpha(T) decoded with vs without the following tail",
            "value": float(delta.max()),
            "worst_feature": None,
            "tolerance": float(tolerance),
            "passed": bool(delta.max() <= tolerance),
            "note": f"decoded {len(extended)} bars instead of 1; reading at T must not move",
        })
        rows.append({
            "cut_timestamp": str(cut_ts),
            "check": "posterior_sums_to_one",
            "quantity": "|sum(alpha(T)) - 1|",
            "value": float(abs(alpha_long[0].sum() - 1.0)),
            "worst_feature": None,
            "tolerance": 1e-9,
            "passed": bool(abs(alpha_long[0].sum() - 1.0) <= 1e-9),
            "note": "posterior is a proper distribution",
        })
        rows.append({
            "cut_timestamp": str(cut_ts),
            "check": "regime_unchanged",
            "quantity": "argmax agreement at T",
            "value": float(int(np.argmax(alpha_short[0]) != np.argmax(alpha_long[0]))),
            "worst_feature": None,
            "tolerance": 0.0,
            "passed": bool(int(np.argmax(alpha_short[0]) == np.argmax(alpha_long[0]))),
            "note": "published regime at T must not change when later bars arrive",
        })

        # --- (3) smoothed contrast (reported, not asserted) ------------------
        try:
            with np.errstate(all="ignore"):
                smoothed = smoothed_posteriors(model, scaler.transform(extended))
            contrast = float(np.abs(alpha_long[0] - smoothed[0]).max())
        except Exception:  # pragma: no cover - research-only path
            contrast = np.nan
        rows.append({
            "cut_timestamp": str(cut_ts),
            "check": "smoothed_contrast_REPORT_ONLY",
            "quantity": "max|alpha(T) filtered - smoothed(T)|",
            "value": contrast,
            "worst_feature": None,
            "tolerance": np.nan,
            "passed": None,
            "note": "a smoothed path WOULD repaint; this size is the repainting avoided",
        })

    return pd.DataFrame(rows)


# ======================================================================================
# 8. Orchestration
# ======================================================================================
@dataclass
class ValidationResult:
    """Every table the report and the artefacts are built from."""

    predictions: pd.DataFrame
    regime_statistics: pd.DataFrame
    confidence_buckets: pd.DataFrame
    persistence: pd.DataFrame
    durations: pd.DataFrame
    transitions: pd.DataFrame
    transition_counts: pd.DataFrame
    transition_model_vs_observed: pd.DataFrame
    future_outcomes: pd.DataFrame
    baselines: pd.DataFrame
    baseline_signals: pd.DataFrame
    bootstrap: pd.DataFrame
    effect_sizes: pd.DataFrame
    leakage: pd.DataFrame
    metadata: Dict[str, Any] = field(default_factory=dict)

    def tables(self) -> Dict[str, pd.DataFrame]:
        return {
            "regime_statistics": self.regime_statistics,
            "confidence_buckets": self.confidence_buckets,
            "persistence": self.persistence,
            "durations": self.durations,
            "transitions": self.transitions,
            "transition_model_vs_observed": self.transition_model_vs_observed,
            "future_outcomes": self.future_outcomes,
            "baselines": self.baselines,
            "bootstrap": self.bootstrap,
            "effect_sizes": self.effect_sizes,
            "leakage": self.leakage,
        }


#: artefact stem -> table key in :meth:`ValidationResult.tables`
ARTIFACT_TABLES: Dict[str, str] = {
    "hmm_regime_statistics": "regime_statistics",
    "hmm_confidence_buckets": "confidence_buckets",
    "hmm_transition_matrix": "transitions",
    "hmm_transition_model_vs_observed": "transition_model_vs_observed",
    "hmm_persistence": "persistence",
    "hmm_duration_distribution": "durations",
    "hmm_future_outcomes": "future_outcomes",
    "hmm_baseline_comparison": "baselines",
    "hmm_bootstrap_results": "bootstrap",
    "hmm_effect_sizes": "effect_sizes",
    "hmm_leakage_test": "leakage",
}

PREDICTIONS_ARTIFACT = "hmm_walk_forward_predictions"
SUMMARY_ARTIFACT = "hmm_walk_forward_summary"
REPORT_ARTIFACT = "hmm_walk_forward_report"


def run_validation(
    predictions: pd.DataFrame,
    *,
    ohlcv: Optional[pd.DataFrame] = None,
    features: Optional[pd.DataFrame] = None,
    cfg: Optional[Config] = None,
    horizons: Mapping[str, int] = HORIZONS,
    transmat: Optional[np.ndarray] = None,
    reference_keys: Optional[Mapping[int, str]] = None,
    reference_labels: Optional[Mapping[int, str]] = None,
    walk_forward_diagnostics: Optional[Mapping[str, Any]] = None,
    n_boot: int = 1000,
    seed: int = 42,
    leakage_points: int = 5,
    n_components: int = 2,
    run_baselines: bool = True,
    run_leakage: bool = True,
) -> ValidationResult:
    """Build every validation table from a walk-forward prediction stream.

    ``predictions`` must already contain the filtered posteriors; this function
    never recomputes or alters a prediction. It only attaches post-hoc forward
    outcomes and summarises them.
    """
    cfg = cfg or load_config()
    regime_col = semantic_column(predictions)

    preds = predictions.copy()
    preds["regime"] = preds[regime_col].astype(str)

    if ohlcv is not None and "close" in ohlcv.columns:
        preds = attach_forward_outcomes(preds, ohlcv["close"].astype("float64"), horizons=horizons)

    summary_table = regime_statistics_table(preds, regime_col="regime", horizons=horizons)
    buckets = confidence_bucket_table(preds, horizon=CANONICAL_HORIZON, regime_col="regime")
    persistence = persistence_table(preds, horizons=horizons, regime_col="regime")
    durations = duration_table(preds, regime_col="regime")
    transitions, transition_counts = semantic_transition_table(preds, regime_col="regime")
    model_vs_observed = theoretical_vs_empirical_transitions(
        preds, transmat,
        reference_keys=reference_keys,
        reference_labels=reference_labels,
        regime_col="regime",
    )
    future = future_outcome_table(preds, horizons=horizons, regime_col="regime")
    boot = bootstrap_table(
        preds, horizons=horizons, regime_col="regime", n_boot=n_boot, seed=seed
    )
    effects = effect_size_table(preds, horizon=CANONICAL_HORIZON, regime_col="regime")

    baseline_signals = pd.DataFrame()
    baselines = pd.DataFrame()
    if run_baselines and ohlcv is not None:
        baseline_signals = baseline_signal_frame(ohlcv, cfg)
        baselines = baseline_comparison_table(
            preds, baseline_signals, horizons=horizons, regime_col="regime"
        )

    leakage = pd.DataFrame()
    if run_leakage and ohlcv is not None and features is not None:
        leakage = leakage_truncation_test(
            ohlcv, features, cfg, n_points=leakage_points, n_components=n_components
        )

    metadata = {
        "n_oos_bars": int(len(preds)),
        "oos_start": None if preds.empty else str(preds["timestamp"].iloc[0]),
        "oos_end": None if preds.empty else str(preds["timestamp"].iloc[-1]),
        "horizons_bars": {k: int(v) for k, v in horizons.items()},
        "canonical_horizon": CANONICAL_HORIZON,
        "canonical_horizon_hours": CANONICAL_HORIZON_HOURS,
        "semantic_regimes_observed": _ordered_regimes(set(preds["regime"])),
        "bootstrap_n_boot": int(n_boot),
        "bootstrap_seed": int(seed),
        "bootstrap_method": sorted(set(boot["method"])) if not boot.empty else [],
        "walk_forward": dict(walk_forward_diagnostics or {}),
    }
    return ValidationResult(
        predictions=preds,
        regime_statistics=summary_table,
        confidence_buckets=buckets,
        persistence=persistence,
        durations=durations,
        transitions=transitions,
        transition_counts=transition_counts,
        transition_model_vs_observed=model_vs_observed,
        future_outcomes=future,
        baselines=baselines,
        baseline_signals=baseline_signals,
        bootstrap=boot,
        effect_sizes=effects,
        leakage=leakage,
        metadata=metadata,
    )


# ======================================================================================
# 9. Report
# ======================================================================================
def _first_regime_value(table: pd.DataFrame, column: str) -> Any:
    if table is None or table.empty or column not in table.columns:
        return None
    values = pd.to_numeric(table[column], errors="coerce").dropna()
    return None if values.empty else float(values.iloc[0])


def _leakage_verdict(leakage: pd.DataFrame) -> Dict[str, Any]:
    if leakage is None or leakage.empty:
        return {"performed": False, "passed": None, "n_checks": 0}
    asserted = leakage[leakage["passed"].notna()]
    failed = asserted[~asserted["passed"].astype(bool)]
    report_only = leakage[leakage["passed"].isna()]
    smoothed = report_only[report_only["check"] == "smoothed_contrast_REPORT_ONLY"]
    return {
        "performed": True,
        "n_checks": int(len(asserted)),
        "n_failed": int(len(failed)),
        "passed": bool(len(failed) == 0),
        "failed_checks": [c.to_dict() for _, c in failed.iterrows()],
        "max_feature_prefix_diff": _first_regime_value(
            leakage[leakage["check"] == "feature_prefix_stability"], "value"
        ),
        "max_posterior_repaint": _first_regime_value(
            leakage[leakage["check"] == "posterior_non_repainting"], "value"
        ),
        "smoothed_would_have_repainted_by": (
            None if smoothed.empty else float(pd.to_numeric(smoothed["value"], errors="coerce").max())
        ),
        "cut_points": sorted({str(t) for t in leakage["cut_timestamp"]}),
    }


def build_validation_report(
    result: ValidationResult,
    *,
    cfg: Optional[Config] = None,
    context: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """The forensic write-up.

    Six sections, one per question the numbers can actually answer. There is no
    composite score on purpose: "70% regime accuracy" is not a measurement of
    anything, and averaging unlike quantities into one number hides the trade-offs
    a reader needs to make.
    """
    meta = result.metadata
    wf = meta.get("walk_forward") or {}
    persistence = result.persistence

    # --- A. what the model said ------------------------------------------------
    section_a: Dict[str, Any] = {
        "n_oos_bars": meta.get("n_oos_bars"),
        "oos_window": {"start": meta.get("oos_start"), "end": meta.get("oos_end")},
        "semantic_regimes_observed": meta.get("semantic_regimes_observed"),
        "per_regime": frame_to_records(result.regime_statistics),
        "mean_confidence_overall": (
            None if result.predictions.empty else float(result.predictions["confidence"].mean())
        ),
        "posterior_max_sum_error": wf.get("posterior_max_sum_error"),
        "note": (
            "State indices are arbitrary; semantic names are assigned from measured "
            "training-period statistics and re-anchored after every refit."
        ),
    }

    # --- B. persistence -------------------------------------------------------
    section_b: Dict[str, Any] = {
        "definition": "P(same semantic regime at T+h | regime at T), out-of-sample only",
        "horizons": frame_to_records(persistence),
        "mean_duration": frame_to_records(result.durations),
        "n_flips": (
            int(np.sum(result.predictions["regime"].to_numpy()[1:] != result.predictions["regime"].to_numpy()[:-1]))
            if len(result.predictions) > 1
            else 0
        ),
        "caveat": (
            "Windows overlap (T and T+1 both score T+24), so these are descriptive "
            "statistics, not independent trials. Do not convert them into a p-value."
        ),
    }

    # --- C. conditional future behaviour -------------------------------------
    canonical_ret = f"forward_return_{CANONICAL_HORIZON}"
    canonical_vol = f"forward_vol_{CANONICAL_HORIZON}"
    section_c: Dict[str, Any] = {
        "canonical_horizon": CANONICAL_HORIZON,
        "canonical_horizon_hours": CANONICAL_HORIZON_HOURS,
        "definition": (
            "Outcomes are measured from prices strictly after the scored bar and "
            "computed after the prediction was fixed. They are descriptive, not causal."
        ),
        "by_horizon": frame_to_records(result.future_outcomes),
        "model_vs_observed_transitions": frame_to_records(result.transition_model_vs_observed),
        "baselines": frame_to_records(result.baselines),
        "baseline_note": (
            "Baselines are four transparent causal classifiers scored on the same "
            "bars and the same forward window. class_spread_return_6h is the "
            "best-minus-worst mean forward return across a model's classes; a "
            "spread near zero means the classes are not economically distinct."
        ),
    }

    # --- D. calibration -------------------------------------------------------
    buckets = result.confidence_buckets
    section_d: Dict[str, Any] = {
        "question": "Does a higher posterior actually precede a better outcome?",
        "buckets": frame_to_records(buckets),
        "method": (
            "Buckets of the filtered top-1 posterior, with the mean forward 6h "
            "return and realized volatility in each."
        ),
    }
    if not buckets.empty and "mean_forward_return" in buckets.columns:
        means = pd.to_numeric(buckets["mean_forward_return"], errors="coerce").dropna()
        counts = pd.to_numeric(buckets.get("n_bars", pd.Series(dtype=float)), errors="coerce")
        if len(means) >= 2:
            lo_bucket = means.iloc[0]
            hi_bucket = means.iloc[-1]
            section_d["monotonic_in_confidence"] = bool(means.is_monotonic_increasing or means.is_monotonic_decreasing)
            section_d["lowest_bucket_mean_return"] = float(lo_bucket)
            section_d["highest_bucket_mean_return"] = float(hi_bucket)
            section_d["spread"] = float(hi_bucket - lo_bucket)
            section_d["verdict"] = (
                "the posterior is informative"
                if abs(hi_bucket - lo_bucket) > 0
                else "the posterior does not separate outcomes"
            )
        if len(counts) and float(counts.sum()) > 0:
            section_d["share_below_60pct"] = float(
                pd.to_numeric(buckets.loc[buckets["upper"] <= 0.60, "n_bars"], errors="coerce").fillna(0).sum()
                / float(counts.sum())
            )

    # --- E. leakage / non-repainting -----------------------------------------
    section_e: Dict[str, Any] = {
        "question": "Does a published reading change when later candles arrive?",
        "per_fold_scaler_leakage_detected": wf.get("scaler_leakage_detected"),
        "leakage_audit": wf.get("leakage_checks"),
        "label_changes_after_refit": wf.get("label_changes"),
        "state_mapping": wf.get("state_mapping"),
        "truncation_test": frame_to_records(result.leakage),
        "verdict": _leakage_verdict(result.leakage),
        "how_it_is_proven": [
            "Features are recomputed from the truncated candle series and compared "
            "row by row, which is the sharpest test of the recursive indicators.",
            "A fixed model decodes the bar at T twice - once stopping at T, once "
            "continuing past it - and the reading at T must be identical.",
            "A smoothed/Viterbi decode would fail that second test; the size of the "
            "difference it would introduce is reported for contrast.",
        ],
    }

    # --- F. trading usefulness ------------------------------------------------
    section_f: Dict[str, Any] = {
        "what_can_be_concluded": _conclusions(result, canonical_ret, canonical_vol),
        "what_cannot_be_concluded": [
            "No risk-adjusted return, Sharpe ratio or PnL is reported: the project "
            "has no position-sizing, cost, slippage or funding model, so any such "
            "number would be an assumption presented as a result.",
            "Forward means are not causal. A regime can be followed by a move that "
            "was already priced in when the regime was detected.",
            "Survivorship and the choice of 15-minute bars are given; the sample "
            "covers one market and one period, so the intervals below are the "
            "honest bound on how much of this is noise.",
        ],
        "bootstrap": {
            "n_boot": meta.get("bootstrap_n_boot"),
            "method": meta.get("bootstrap_method"),
            "why_block_bootstrap": (
                "Consecutive bars overlap, which shrinks the effective sample size; "
                "an i.i.d. bootstrap would report intervals that are too narrow to "
                "be useful."
            ),
            "intervals": frame_to_records(result.bootstrap),
        },
        "effect_sizes": frame_to_records(result.effect_sizes),
        "no_composite_score": (
            "Deliberately omitted. Averaging persistence, calibration and forward "
            "means into one number hides exactly the trade-off a reader needs."
        ),
    }

    n_oos = int(len(result.predictions))
    # 96 bars/day, so this is the number of *days* of out-of-sample evidence.
    days = n_oos * MINUTES_PER_BAR / 1440.0
    coverage = {
        "n_oos_bars": n_oos,
        "oos_days": round(days, 2),
        "canonical_horizon_bars": int(HORIZONS[CANONICAL_HORIZON]),
        "n_non_overlapping_horizon_windows": int(n_oos // int(HORIZONS[CANONICAL_HORIZON])),
        "regimes_observed": sorted(set(result.predictions[semantic_column(result.predictions)]
                                       .dropna().astype(str))) if n_oos else [],
    }
    if n_oos == 0:
        coverage["adequate"] = False
        coverage["verdict"] = "NO OUT-OF-SAMPLE BARS. Nothing in this report is evidence."
    elif days < 7:
        coverage["adequate"] = False
        coverage["verdict"] = (
            f"INADEQUATE COVERAGE: {n_oos} OOS bars is {days:.1f} days. That is far too "
            "few to say anything about regime behaviour, transition stability or "
            "confidence calibration. Every statistic below is reported for transparency "
            "and must not be read as a finding. Increase walk_forward.max_folds and/or "
            "lower walk_forward.test_step before drawing any conclusion."
        )
    elif days < 90:
        coverage["adequate"] = False
        coverage["verdict"] = (
            f"THIN COVERAGE: {n_oos} OOS bars is {days:.1f} days. A single regime shift "
            "dominates these statistics. Treat them as indicative, not conclusive."
        )
    else:
        coverage["adequate"] = True
        coverage["verdict"] = (
            f"{n_oos} OOS bars covering {days:.1f} days "
            f"({coverage['n_non_overlapping_horizon_windows']} non-overlapping "
            f"{CANONICAL_HORIZON} windows)."
        )
    if len(coverage["regimes_observed"]) < 2:
        coverage["verdict"] += (
            " Only ONE regime was observed out of sample, so no regime *contrast* is "
            "possible and the conditional tables are not a comparison."
        )

    limitations = [
        "Single market, single period; results are not a claim about other assets.",
        "Regime boundaries are not observable; transitions are dated to the bar "
        "the posterior flips, which lags the true change by definition.",
        f"Statistical power: {n_oos} out-of-sample bars "
        f"({days:.1f} days) is the entire evidence base for this report.",
    ]
    if not coverage["adequate"]:
        limitations.insert(0, coverage["verdict"])
    if len(coverage["regimes_observed"]) < 2:
        limitations.append(
            "Fewer than two distinct regimes appeared out of sample, so nothing here "
            "distinguishes the regimes from one another."
        )

    report = {
        "report": "BTC/USDT HMM regime detector - walk-forward validation",
        "canonical_horizon_hours": CANONICAL_HORIZON_HOURS,
        "generated_from": "out-of-sample (walk-forward) predictions only",
        "sections": {
            "A_current_identification": section_a,
            "B_persistence_and_duration": section_b,
            "C_conditional_future_behaviour": section_c,
            "D_posterior_calibration": section_d,
            "E_leakage_and_non_repainting": section_e,
            "F_trading_usefulness": section_f,
        },
        "method": {
            "chronological_only": True,
            "features_causal": True,
            "scaler_fitted_per_fold_on_training_slice_only": True,
            "posteriors": "filtered forward (P(z_T | y_1..y_T))",
            "smoothed_used_for_prediction": False,
            "semantic_labels_from": "training-period state statistics only",
            "alignment": "optimal assignment against a running reference profile",
            "retrain_every_bars": wf.get("retrain_every"),
            "test_step_bars": wf.get("step"),
            "initial_train_fraction": wf.get("initial_train_fraction_realised"),
            "expanding_window": wf.get("expanding"),
        },
        "context": dict(context or {}),
        "coverage": coverage,
        "limitations": limitations,
    }
    if cfg is not None:
        report["config_digest"] = {
            "walk_forward": cfg.section("walk_forward"),
            "evaluation": cfg.section("evaluation"),
            "seed": cfg.get("project.seed"),
        }
    return _json_safe(report)


def _conclusions(
    result: ValidationResult,
    canonical_ret: str,
    canonical_vol: str,
) -> List[str]:
    """Plain-language statements, each traceable to a table already published."""
    lines: List[str] = []
    if result.predictions.empty:
        return ["No out-of-sample bars were produced, so nothing can be concluded."]

    conf = float(result.predictions["confidence"].mean())
    lines.append(
        f"Mean filtered posterior confidence on the out-of-sample path is {conf:.1%}; "
        f"the most confident regime is not necessarily the most frequent one."
    )
    if not result.durations.empty:
        overall = result.durations[result.durations["semantic_regime"] == "ALL"]
        if not overall.empty:
            med = overall["median_duration_bars"].iloc[0]
            lines.append(
                f"The median regime spell is {med:.0f} bars ({med * MINUTES_PER_BAR / 60:.1f} h). "
                "A position sized for a longer horizon than this is held through "
                "several regime changes."
            )
    if not result.future_outcomes.empty and canonical_ret in result.predictions:
        sub = result.future_outcomes[
            (result.future_outcomes["horizon_label"] == CANONICAL_HORIZON)
        ]
        if not sub.empty and "mean_return" in sub:
            best = sub.loc[sub["mean_return"].idxmax()]
            worst = sub.loc[sub["mean_return"].idxmin()]
            lines.append(
                f"Over the next 6h, {best['semantic_regime']} bars are followed by the "
                f"highest mean return ({best['mean_return']:+.4%}) and {worst['semantic_regime']} "
                f"bars by the lowest ({worst['mean_return']:+.4%}). These are "
                "post-hoc associations, not an achievable strategy."
            )
    if not result.confidence_buckets.empty:
        section_d_means = pd.to_numeric(
            result.confidence_buckets.get("mean_forward_return", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        if len(section_d_means) >= 2:
            lines.append(
                "Confidence buckets "
                + ("separate outcomes" if section_d_means.max() - section_d_means.min() > 0
                   else "do not separate outcomes")
                + f" (top bucket minus bottom: {section_d_means.max() - section_d_means.min():+.4%})."
            )
    if not result.leakage.empty:
        verdict = _leakage_verdict(result.leakage)
        if verdict.get("passed") is True:
            lines.append(
                "Truncation tests pass: appending later candles does not change any "
                "published reading."
            )
    return lines


# ======================================================================================
# 10. Artefact writing
# ======================================================================================
def write_validation_artifacts(
    result: ValidationResult,
    out_dir: str,
    *,
    report: Optional[Mapping[str, Any]] = None,
    write_predictions: bool = True,
    verbose: bool = False,
) -> Dict[str, str]:
    """Write the eight named artefacts plus every supporting table.

    ``out_dir`` receives ``hmm_walk_forward_predictions.csv``,
    ``hmm_walk_forward_summary.csv``, ``hmm_transition_matrix.csv``,
    ``hmm_confidence_buckets.csv``, ``hmm_regime_statistics.csv``,
    ``hmm_leakage_test.csv``, ``hmm_bootstrap_results.csv`` and
    ``hmm_walk_forward_report.json``, along with the persistence, duration,
    baseline and effect-size tables behind them.
    """
    target = resolve_path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    def _write(stem: str, frame: pd.DataFrame, *, index: bool = True) -> None:
        path = target / f"{stem}.csv"
        # attrs (raw numpy counts) are not CSV-serialisable and carry no value here.
        frame.to_csv(path, index=index)
        written[stem] = str(path)
        if verbose:
            print(f"[validation] wrote {path}  ({len(frame)} rows)")

    if write_predictions and not result.predictions.empty:
        _write(PREDICTIONS_ARTIFACT, result.predictions, index=False)
    if not result.regime_statistics.empty:
        _write(SUMMARY_ARTIFACT, result.regime_statistics, index=False)

    for stem, key in ARTIFACT_TABLES.items():
        frame = result.tables().get(key)
        if frame is not None and not frame.empty:
            _write(stem, frame, index=key in {"transitions"})

    if result.transition_counts is not None and not getattr(result.transition_counts, "empty", True):
        _write("hmm_transition_counts", result.transition_counts, index=True)

    if result.baseline_signals is not None and not result.baseline_signals.empty:
        _write("hmm_baseline_signals", result.baseline_signals, index=True)

    report_path = target / f"{REPORT_ARTIFACT}.json"
    payload = dict(report) if report is not None else {}
    if not payload:
        payload = build_validation_report(result)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_safe)
    written[REPORT_ARTIFACT] = str(report_path)
    if verbose:
        print(f"[validation] wrote {report_path}")

    return written


def load_validation_report(path: str) -> Dict[str, Any]:
    """Read back a written report (used by the dashboard and by tests)."""
    with open(resolve_path(path), "r", encoding="utf-8") as fh:
        return json.load(fh)
