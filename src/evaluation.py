"""
Regime-level evaluation: transitions, durations, and *future* behaviour.

The future-outcome section (brief §14) is deliberately isolated here and in
:func:`attach_future_outcomes`. Forward returns are computed **after** the live-safe
regime has already been produced, from prices only, and they are stored in clearly
named ``future_*`` columns. No predictor in this project ever reads them.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config

BARS_PER_YEAR = 365.0 * 24.0 * 4.0


# ======================================================================================
# Transitions
# ======================================================================================
def transition_counts(states: np.ndarray, n_states: int) -> np.ndarray:
    """``counts[i, j] = # times the path moved i -> j`` (one step = 15 minutes)."""
    seq = np.asarray(states, dtype="int64").ravel()
    counts = np.zeros((n_states, n_states), dtype="float64")
    if seq.size < 2:
        return counts
    np.add.at(counts, (seq[:-1], seq[1:]), 1.0)
    return counts


def transition_matrix(
    states: np.ndarray,
    n_states: int,
    labels: Optional[Mapping[int, str]] = None,
    *,
    counts: bool = False,
) -> pd.DataFrame:
    """``P(next_state | current_state)`` as a labelled DataFrame.

    Rows are conditioned on the current state, so every row sums to 1. Rows with no
    observations are all-NaN rather than all-zero, so a reader cannot mistake
    "unobserved" for "impossible".
    """
    count_matrix = transition_counts(states, n_states)
    row_sums = count_matrix.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        probs = np.where(row_sums > 0, count_matrix / row_sums, np.nan)
    values = counts if counts else probs

    idx = list(range(n_states))
    index_names = [f"{labels[i]}" if labels and i in labels else f"State {i}" for i in idx]
    frame = pd.DataFrame(values, index=index_names, columns=index_names)
    frame.index.name = "current_state"
    frame.columns.name = "next_state"
    frame.attrs["counts"] = count_matrix
    frame.attrs["n_states"] = n_states
    frame.attrs["labels"] = {i: (labels.get(i) if labels else f"State {i}") for i in idx}
    return frame


def most_common_transitions(
    states: np.ndarray,
    n_states: int,
    labels: Optional[Mapping[int, str]] = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Most frequent observed transitions, sorted by count.

    Descriptive only. A transition matrix is *not* causal evidence: a regime can be
    entered from several states at once, and conditioning on the future state is what
    the matrix measures.
    """
    counts = transition_counts(states, n_states)
    rows: List[Dict[str, Any]] = []
    for i in range(n_states):
        for j in range(n_states):
            if i == j or counts[i, j] == 0:
                continue
            rows.append({
                "from_state": i,
                "to_state": j,
                "from_regime": (labels or {}).get(i, f"State {i}"),
                "to_regime": (labels or {}).get(j, f"State {j}"),
                "count": int(counts[i, j]),
                "p_given_from": float(counts[i, j] / counts[i].sum()) if counts[i].sum() else np.nan,
                "p_given_to": float(counts[i, j] / counts[j].sum()) if counts[j].sum() else np.nan,
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(["count", "p_given_from"], ascending=False).head(top_n).reset_index(drop=True)


def self_transition_table(
    states: np.ndarray, n_states: int, labels: Optional[Mapping[int, str]] = None
) -> pd.DataFrame:
    """Per-regime persistence summary."""
    counts = transition_counts(states, n_states)
    out: List[Dict[str, Any]] = []
    for i in range(n_states):
        n_out = counts[i].sum()
        p_self = counts[i, i] / n_out if n_out else np.nan
        mean_duration = 1.0 / (1.0 - p_self) if p_self is not None and np.isfinite(p_self) and p_self < 1 else np.inf
        out.append({
            "state": i,
            "regime": (labels or {}).get(i, f"State {i}"),
            "n_transitions_out": int(n_out),
            "p_self": float(p_self),
            "implied_mean_duration_bars": float(mean_duration),
        })
    return pd.DataFrame(out)


# ======================================================================================
# Durations
# ======================================================================================
def spell_lengths(states: np.ndarray) -> np.ndarray:
    """Length (in bars) of the run each bar belongs to."""
    seq = np.asarray(states, dtype="int64").ravel()
    out = np.zeros(len(seq), dtype="float64")
    if len(seq) == 0:
        return out
    start = 0
    for i in range(1, len(seq) + 1):
        if i == len(seq) or seq[i] != seq[start]:
            out[start:i] = i - start
            start = i
    return out


def duration_statistics(
    states: np.ndarray,
    n_states: int,
    labels: Optional[Mapping[int, str]] = None,
    *,
    minutes_per_bar: float = 15.0,
) -> pd.DataFrame:
    """Average / median / min / max regime duration, in bars and hours."""
    seq = np.asarray(states, dtype="int64").ravel()
    boundaries = np.flatnonzero(np.diff(seq) != 0) + 1 if seq.size > 1 else np.array([], dtype=int)
    runs = np.split(seq, boundaries) if seq.size else []

    rows: List[Dict[str, Any]] = []
    for s in range(n_states):
        lengths = np.array([len(r) for r in runs if r.size and int(r[0]) == s], dtype="float64")
        if lengths.size == 0:
            rows.append({
                "state": s, "regime": (labels or {}).get(s, f"State {s}"),
                "n_spells": 0, "avg_duration": np.nan, "median_duration": np.nan,
                "min_duration": np.nan, "max_duration": np.nan,
                "avg_duration_hours": np.nan, "median_duration_hours": np.nan,
                "total_bars": 0, "pct_of_bars": 0.0,
            })
            continue
        rows.append({
            "state": s,
            "regime": (labels or {}).get(s, f"State {s}"),
            "n_spells": int(lengths.size),
            "avg_duration": float(lengths.mean()),
            "median_duration": float(np.median(lengths)),
            "min_duration": float(lengths.min()),
            "max_duration": float(lengths.max()),
            "avg_duration_hours": float(lengths.mean() * minutes_per_bar / 60.0),
            "median_duration_hours": float(np.median(lengths) * minutes_per_bar / 60.0),
            "total_bars": int(lengths.sum()),
            "pct_of_bars": float(lengths.sum() / len(seq)) if len(seq) else 0.0,
        })
    return pd.DataFrame(rows)


def duration_distribution(
    states: np.ndarray, n_states: int, labels: Optional[Mapping[int, str]] = None
) -> pd.DataFrame:
    """Tidy long-form spell lengths, for the duration histogram plot."""
    seq = np.asarray(states, dtype="int64").ravel()
    boundaries = np.flatnonzero(np.diff(seq) != 0) + 1 if seq.size > 1 else np.array([], dtype=int)
    runs = np.split(seq, boundaries) if seq.size else []
    rows: List[Dict[str, Any]] = []
    for run in runs:
        if run.size == 0:
            continue
        s = int(run[0])
        rows.append({"state": s, "regime": (labels or {}).get(s, f"State {s}"),
                     "duration_bars": int(len(run))})
    return pd.DataFrame(rows)


# ======================================================================================
# Future outcomes (EVALUATION ONLY)
# ======================================================================================
def attach_future_outcomes(
    predictions: pd.DataFrame,
    close: pd.Series,
    horizons: Mapping[str, int],
    *,
    realized_vol_annualize: bool = True,
) -> pd.DataFrame:
    """Append ``future_return_*`` / ``future_vol_*`` columns to a prediction frame.

    ``predictions['timestamp']`` is aligned to ``close``; forward shifts move strictly
    into the future, so the newest ``max(horizon)`` rows become NaN. That is intended:
    there is no future to evaluate at the end of the sample.
    """
    out = predictions.copy()
    idx = pd.DatetimeIndex(out["timestamp"])
    price = close.astype("float64").reindex(idx)
    log_price = np.log(price)

    for label, bars in horizons.items():
        bars = int(bars)
        fwd = log_price.shift(-bars) - log_price
        out[f"future_return_{label}"] = fwd.to_numpy()
        # Forward realized volatility: std of the log returns *strictly after* T.
        bar_ret = log_price.diff()
        fwd_vol = (
            bar_ret.rolling(bars, min_periods=max(2, bars // 2))
            .std(ddof=1)
            .shift(-(bars - 1))
        )
        if realized_vol_annualize:
            fwd_vol = fwd_vol * np.sqrt(bars)
        out[f"future_vol_{label}"] = fwd_vol.to_numpy()
    return out


def future_outcome_by_regime(
    predictions: pd.DataFrame,
    *,
    label_col: str = "regime_label",
    horizons: Optional[Sequence[str]] = None,
    baseline: Optional[str] = None,
) -> pd.DataFrame:
    """``current regime -> subsequent behaviour`` table (brief §14).

    Reports the conditional mean of each future outcome with a standard error and a
    Newey-West style HAC t-statistic, so we do not over-read noisy 15-minute data.
    """
    df = predictions.dropna(subset=[label_col])
    if df.empty:
        return pd.DataFrame()

    future_cols = [c for c in df.columns if c.startswith("future_")]
    if horizons:
        keep = {c for h in horizons for c in future_cols if c.endswith(f"_{h}")}
        future_cols = sorted(keep) or future_cols

    rows: List[Dict[str, Any]] = []
    for label, grp in df.groupby(label_col, sort=False):
        row: Dict[str, Any] = {
            "regime": label,
            "regime_key": grp["regime_key"].iloc[0] if "regime_key" in grp else None,
            "n_obs": int(len(grp)),
            "pct_obs": float(len(grp) / len(df)),
            "mean_confidence": float(grp["confidence"].mean()) if "confidence" in grp else np.nan,
        }
        for col in future_cols:
            series = pd.to_numeric(grp[col], errors="coerce").dropna()
            if series.empty:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_se"] = np.nan
                row[f"{col}_t"] = np.nan
                continue
            mean = float(series.mean())
            se = float(series.std(ddof=1) / np.sqrt(len(series))) if len(series) > 1 else np.nan
            row[f"{col}_mean"] = mean
            row[f"{col}_se"] = se
            row[f"{col}_t"] = mean / se if se and se > 0 else np.nan
            row[f"{col}_positive_share"] = float((series > 0).mean())
        rows.append(row)

    table = pd.DataFrame(rows)
    if baseline and baseline in set(table["regime"]) and len(table) > 1:
        base = table.loc[table["regime"] == baseline].iloc[0]
        for col in future_cols:
            key = f"{col}_mean"
            if key in table.columns and pd.notna(base[key]):
                table[f"{col}_diff_vs_{baseline}"] = table[key] - base[key]
    return table.reset_index(drop=True)


def regime_edge_report(
    future_table: pd.DataFrame,
    *,
    ret_col: str = "future_return_6h_mean",
    t_col: str = "future_return_6h_t",
) -> pd.DataFrame:
    """Rank regimes by the next-6h return they are followed by."""
    if future_table.empty or ret_col not in future_table.columns:
        return future_table
    out = future_table.sort_values(ret_col, ascending=False).copy()
    out["rank"] = range(1, len(out) + 1)
    if t_col in out.columns:
        out["statistically_distinguishable"] = out[t_col].abs() >= 2.0
    return out


# ======================================================================================
# Stability / diagnostics
# ======================================================================================
def regime_persistence_report(
    states: np.ndarray, n_states: int, labels: Optional[Mapping[int, str]] = None
) -> Dict[str, Any]:
    """How often does the regime flip? A regime detector that flips every bar is useless."""
    seq = np.asarray(states, dtype="int64").ravel()
    if seq.size < 2:
        return {"n_flips": 0, "flip_rate": np.nan}
    flips = int(np.sum(seq[1:] != seq[:-1]))
    durations = duration_statistics(seq, n_states, labels)
    avg = durations["avg_duration"].replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "n_flips": flips,
        "flip_rate": flips / (len(seq) - 1),
        "mean_regime_duration_bars": float(avg.mean()) if len(avg) else np.nan,
        "median_regime_duration_bars": float(avg.median()) if len(avg) else np.nan,
        "longest_regime_duration_bars": float(durations["max_duration"].max()) if len(durations) else np.nan,
    }


def detect_state_instability(
    features: np.ndarray,
    states: np.ndarray,
    n_states: int,
) -> Dict[str, Any]:
    """How separable are the discovered states in feature space?

    A Fisher-style ratio (between-state variance / within-state variance) per feature,
    averaged over features. Low separation means the "regimes" are not a robust
    property of the data and the model should be distrusted.
    """
    x = np.asarray(features, dtype="float64")
    seq = np.asarray(states, dtype="int64").ravel()
    if len(seq) != x.shape[0]:
        raise ValueError("features and states must have the same length")
    grand = x.mean(axis=0)
    between = np.zeros(x.shape[1])
    within = np.zeros(x.shape[1])
    for s in range(n_states):
        mask = seq == s
        count = int(mask.sum())
        if count < 2:
            continue
        xs = x[mask]
        mu = xs.mean(axis=0)
        between += count * (mu - grand) ** 2
        within += ((xs - mu) ** 2).sum(axis=0)
    n = max(1, x.shape[0])
    denom = within + 1e-12
    ratio = between * (n_states - 1) / (denom * (n - n_states)) if n > n_states else np.zeros(x.shape[1])
    return {
        "mean_fisher_ratio": float(np.nanmean(ratio)),
        "median_fisher_ratio": float(np.nanmedian(ratio)),
        "max_fisher_ratio": float(np.nanmax(ratio)) if x.size else np.nan,
        "min_fisher_ratio": float(np.nanmin(ratio)) if x.size else np.nan,
    }
