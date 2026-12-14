"""
Regime characterisation and *inferred* (never assumed) labelling.

The HMM produces anonymous states ``0..K-1``. Their indices carry no meaning: two EM
runs on the same data can renumber every state, and a walk-forward refit will
relabel the whole model. This module therefore:

1. measures the statistical profile of every state
   (:func:`compute_state_statistics`);
2. assigns a human-readable label with an explicit, auditable rule cascade
   (:func:`assign_regime_labels`);
3. de-duplicates labels so a probability dictionary never has colliding keys
   (:func:`deduplicate_labels`);
4. keeps labels stable across retrains by matching new states to reference states
   (:func:`align_states_by_profile`).

Label rule cascade (in priority order), using thresholds from the ``interpretation``
config section::

    vol_tier  = HIGH   if state_vol / median_state_vol >= vol_high_ratio
                LOW    if state_vol / median_state_vol <= vol_low_ratio
                NORMAL otherwise
    trending  = state ADX >= adx_trending
    direction = BULL if mean_return >  +trend_deadband
                BEAR if mean_return <  -trend_deadband
                FLAT otherwise
                (soft overrides using close position in range, EMA slope and RSI)

    if trending and direction in (BULL, BEAR):  "Bull Trend" / "Bear Trend"
    elif trending and direction == FLAT:         "Sideways / Range"  (trend present, no net drift)
    elif vol_tier == HIGH:                       "High Volatility"
    elif vol_tier == LOW:                        "Low Volatility"
    else:                                        "Sideways / Range"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .config import Config

BARS_PER_YEAR = 365.0 * 24.0 * 4.0  # 96 x 15m bars per day

#: Canonical regime keys used for colouring and for the QuantNet payload.
KEYS = ("BULL", "BEAR", "SIDEWAYS", "HIGH_VOL", "LOW_VOL")


# ======================================================================================
# Weighted statistics helpers
# ======================================================================================
def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0:
        return float("nan")
    return float(np.dot(values, weights) / total)


def weighted_var(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0:
        return float("nan")
    mu = np.dot(values, weights) / total
    return float(np.dot(weights, (values - mu) ** 2) / total)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float = 0.5) -> float:
    total = float(weights.sum())
    if total <= 0 or values.size == 0:
        return float("nan")
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cumulative = np.cumsum(w) / total
    if cumulative[-1] <= 0:
        return float("nan")
    cumulative = np.clip(cumulative, 0.0, 1.0)
    idx = int(np.searchsorted(cumulative, q, side="left"))
    idx = min(max(idx, 0), v.size - 1)
    return float(v[idx])


# ======================================================================================
# State profile
# ======================================================================================
STAT_COLUMNS: Tuple[str, ...] = (
    "state",
    "label",
    "regime_key",
    "n_obs",
    "pct_obs",
    "mean_return",
    "median_return",
    "return_std",
    "annualized_vol",
    "atr_percent",
    "adx",
    "rsi",
    "volume_zscore",
    "trend_slope",
    "close_position_in_range",
    "mean_volume",
    "median_volume",
    "n_spells",
    "avg_duration",
    "median_duration",
    "min_duration",
    "max_duration",
)


def compute_state_statistics(
    state_sequence: Sequence[int] | np.ndarray,
    features: pd.DataFrame,
    *,
    posteriors: Optional[np.ndarray] = None,
    ohlcv: Optional[pd.DataFrame] = None,
    duration_unit_minutes: float = 15.0,
) -> pd.DataFrame:
    """Profile each state from measured statistics.

    Parameters
    ----------
    state_sequence:
        Hard state assignment per bar.
    features:
        Feature frame aligned to ``state_sequence`` (must contain the evidence columns).
    posteriors:
        Optional ``(T, K)`` posterior matrix. When given, statistics are
        posterior-weighted, which is the EM-consistent estimator of state-conditional
        moments and is far more stable than hard arg-max assignment.
    ohlcv:
        Optional raw frame, used only for the ``mean_volume`` / ``median_volume``
        columns (never for the state assignment itself).
    """
    states = np.asarray(state_sequence, dtype="int64").ravel()
    n = len(states)
    if n == 0:
        return pd.DataFrame(columns=list(STAT_COLUMNS))
    n_states = int(states.max()) + 1

    if posteriors is not None:
        posteriors = np.asarray(posteriors, dtype="float64")
        if len(posteriors) != n:
            raise ValueError("posteriors and state_sequence have different lengths")
        n_states = max(n_states, posteriors.shape[1])

    cols = features.columns
    ret_col = "log_return_15m" if "log_return_15m" in cols else None
    slope_col = next((c for c in ("ema_slope", "ema_slope_slow", "price_vs_ema_20") if c in cols), None)
    vol_z_col = "volume_zscore" if "volume_zscore" in cols else None

    arrays = {
        name: features[name].to_numpy(dtype="float64")
        if name in cols else np.full(n, np.nan)
        for name in ("log_return_15m", "atr_percent", "adx", "rsi", "volume_zscore",
                     "ema_slope", "close_position_in_range")
    }
    if vol_z_col is None:
        arrays["volume_zscore"] = np.full(n, np.nan)

    volume = None
    if ohlcv is not None and "volume" in ohlcv.columns:
        common = ohlcv.index.intersection(features.index)
        vol_series = ohlcv.loc[common, "volume"].astype("float64")
        volume = vol_series.reindex(features.index).to_numpy(dtype="float64")

    rows: List[Dict[str, Any]] = []
    for state in range(n_states):
        if posteriors is not None:
            w = posteriors[:, state]
            mask = w > 1e-6
        else:
            w = np.ones(n, dtype="float64")
            mask = states == state

        n_obs = int(np.sum(states == state)) if posteriors is None else int(round(float(w.sum())))
        w_masked = w[mask]
        w_masked = w_masked / w_masked.sum() if w_masked.sum() > 0 else w_masked

        def wmean(key: str) -> float:
            v = arrays[key][mask]
            if v.size == 0 or not np.isfinite(v).all():
                finite = np.isfinite(v)
                if finite.sum() == 0:
                    return float("nan")
                v, wm = v[finite], w_masked[finite]
                wm = wm / wm.sum()
            else:
                v, wm = v, w_masked
            return weighted_mean(v, wm)

        def wstd(key: str) -> float:
            v = arrays[key][mask]
            finite = np.isfinite(v)
            if finite.sum() == 0:
                return float("nan")
            v, wm = v[finite], w_masked[finite]
            wm = wm / wm.sum()
            return float(np.sqrt(max(weighted_var(v, wm), 0.0)))

        def wquantile(key: str, q: float) -> float:
            v = arrays[key][mask]
            finite = np.isfinite(v)
            if finite.sum() == 0:
                return float("nan")
            v, wm = v[finite], w_masked[finite]
            wm = wm / wm.sum()
            return weighted_quantile(v, wm, q)

        returns = arrays["log_return_15m"][mask]
        finite_ret = np.isfinite(returns)
        ret_mean = wmean("log_return_15m")
        ret_std = wstd("log_return_15m")
        durations = _spell_lengths(states, state)

        vol_mean = None
        vol_median = None
        if volume is not None:
            vm = volume[mask]
            finite = np.isfinite(vm)
            if finite.sum():
                vv = vm[finite]
                wv = w_masked[finite]
                wv = wv / wv.sum()
                vol_mean = weighted_mean(vv, wv)
                vol_median = weighted_quantile(vv, wv, 0.5)

        rows.append({
            "state": state,
            "label": f"State {state}",
            "regime_key": "SIDEWAYS",
            "n_obs": n_obs,
            "pct_obs": n_obs / n,
            "mean_return": ret_mean,
            "median_return": wquantile("log_return_15m", 0.5),
            "return_std": ret_std,
            "annualized_vol": ret_std * np.sqrt(BARS_PER_YEAR) if np.isfinite(ret_std) else float("nan"),
            "atr_percent": wmean("atr_percent"),
            "adx": wmean("adx"),
            "rsi": wmean("rsi"),
            "volume_zscore": wmean("volume_zscore"),
            "trend_slope": wmean(slope_col) if slope_col else wmean("ema_slope"),
            "close_position_in_range": wmean("close_position_in_range"),
            "mean_volume": vol_mean,
            "median_volume": vol_median,
            "n_spells": int(durations.size),
            "avg_duration": float(durations.mean()) if durations.size else 0.0,
            "median_duration": float(np.median(durations)) if durations.size else 0.0,
            "min_duration": float(durations.min()) if durations.size else 0.0,
            "max_duration": float(durations.max()) if durations.size else 0.0,
        })

    return pd.DataFrame(rows, columns=list(STAT_COLUMNS))


def _spell_lengths(states: np.ndarray, state: int) -> np.ndarray:
    boundaries = np.flatnonzero(np.diff(states) != 0) + 1
    runs = np.split(states, boundaries)
    return np.array([len(r) for r in runs if r.size and int(r[0]) == int(state)], dtype="float64")


# ======================================================================================
# Labelling
# ======================================================================================
@dataclass
class LabelRule:
    name: str
    value: Any
    passed: bool
    detail: str


def assign_regime_labels(
    stats: pd.DataFrame,
    cfg: Optional[Config] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Apply the documented rule cascade and return ``(labelled_stats, audit)``."""
    if cfg is None:
        from .config import load_config
        cfg = load_config()

    th = {
        "deadband": float(cfg.get("interpretation.trend_deadband", 0.00015)),
        "adx_trending": float(cfg.get("interpretation.adx_trending", 25.0)),
        "adx_strong": float(cfg.get("interpretation.adx_strong", 40.0)),
        "vol_high_ratio": float(cfg.get("interpretation.vol_high_ratio", 1.20)),
        "vol_low_ratio": float(cfg.get("interpretation.vol_low_ratio", 0.80)),
        "close_pos_bull": float(cfg.get("interpretation.close_pos_bull", 0.60)),
        "close_pos_bear": float(cfg.get("interpretation.close_pos_bear", 0.40)),
        "vol_z_significant": float(cfg.get("interpretation.volume_z_significant", 0.50)),
    }

    # Callers pass different subsets of the statistics (the walk-forward path carries
    # only the fields it aligns on). Normalise here so the rule cascade can rely on
    # every column being present; absent statistics degrade to "no evidence" rather
    # than raising KeyError.
    stats = stats.copy()
    for column in ("annualized_vol", "atr_percent", "adx", "mean_return", "trend_slope",
                   "close_position_in_range", "rsi", "volume_zscore"):
        if column not in stats.columns:
            stats[column] = np.nan

    vol_ref = float(np.nanmedian(stats["annualized_vol"].to_numpy(dtype="float64")))
    if not np.isfinite(vol_ref) or vol_ref <= 0:
        vol_ref = float(np.nanmedian(stats["atr_percent"].to_numpy(dtype="float64"))) or 1.0

    labelled = stats.copy()
    labels: List[str] = []
    keys: List[str] = []
    interpretations: List[str] = []
    audits: List[Dict[str, Any]] = []

    for _, row in labelled.iterrows():
        state = int(row["state"])
        vol = float(row["annualized_vol"]) if np.isfinite(row["annualized_vol"]) else float("nan")
        adx_v = float(row["adx"]) if np.isfinite(row["adx"]) else 0.0
        mean_ret = float(row["mean_return"]) if np.isfinite(row["mean_return"]) else 0.0
        slope = float(row["trend_slope"]) if np.isfinite(row["trend_slope"]) else 0.0
        cpr = float(row["close_position_in_range"]) if np.isfinite(row["close_position_in_range"]) else 0.5
        rsi_v = float(row["rsi"]) if np.isfinite(row["rsi"]) else 50.0
        vol_z = float(row["volume_zscore"]) if np.isfinite(row["volume_zscore"]) else 0.0

        vol_ratio = vol / vol_ref if vol_ref else np.nan
        if np.isfinite(vol_ratio) and vol_ratio >= th["vol_high_ratio"]:
            vol_tier = "HIGH"
        elif np.isfinite(vol_ratio) and vol_ratio <= th["vol_low_ratio"]:
            vol_tier = "LOW"
        else:
            vol_tier = "NORMAL"

        trending = adx_v >= th["adx_trending"]
        strong_trend = adx_v >= th["adx_strong"]

        direction = "FLAT"
        if mean_ret > th["deadband"]:
            direction = "BULL"
        elif mean_ret < -th["deadband"]:
            direction = "BEAR"
        # Soft overrides: the state's aggregate return is a weak signal, so let the
        # candle-close location, EMA slope and RSI break near-zero ties.
        if direction == "FLAT":
            if cpr >= th["close_pos_bull"] and slope > 0 and rsi_v >= 55.0:
                direction = "BULL"
            elif cpr <= th["close_pos_bear"] and slope < 0 and rsi_v <= 45.0:
                direction = "BEAR"

        rules: List[LabelRule] = [
            LabelRule("vol_tier", vol_tier, True,
                      f"annualized_vol={vol:.1%} vs cross-state median {vol_ref:.1%} -> ratio {vol_ratio:.2f}"),
            LabelRule("trending", trending, trending,
                      f"ADX={adx_v:.1f} vs threshold {th['adx_trending']:.0f}"),
            LabelRule("strong_trend", strong_trend, strong_trend,
                      f"ADX={adx_v:.1f} vs threshold {th['adx_strong']:.0f}"),
            LabelRule("direction", direction, direction != "FLAT",
                      f"mean 15m return={mean_ret:+.5%} (deadband +/-{th['deadband']:.5%}), "
                      f"close_pos={cpr:.2f}, EMA slope={slope:+.5f}, RSI={rsi_v:.1f}"),
        ]

        # -- family selection (priority order) ---------------------------------
        if trending and direction in {"BULL", "BEAR"}:
            label = f"{'Bull' if direction == 'BULL' else 'Bear'} Trend"
            key = direction
            why = (f"ADX {adx_v:.1f} >= {th['adx_trending']:.0f} with "
                   f"{'positive' if direction == 'BULL' else 'negative'} mean return "
                   f"{mean_ret:+.4%}/bar and EMA slope {slope:+.5f} -> directional trend")
        elif trending and direction == "FLAT":
            label = "Sideways / Range"
            key = "SIDEWAYS"
            why = (f"ADX {adx_v:.1f} shows directional movement but the net drift is inside "
                   f"the +/-{th['deadband']:.5%} deadband -> no net trend")
        elif vol_tier == "HIGH":
            label = "High Volatility"
            key = "HIGH_VOL"
            why = (f"annualized vol {vol:.1%} is {vol_ratio:.2f}x the cross-state median with "
                   f"ADX {adx_v:.1f} ('{'trending' if trending else 'non-trending'}') -> volatility regime")
        elif vol_tier == "LOW":
            label = "Low Volatility"
            key = "LOW_VOL"
            why = (f"annualized vol {vol:.1%} is only {vol_ratio:.2f}x the cross-state median "
                   f"with ADX {adx_v:.1f} -> compressed range")
        else:
            label = "Sideways / Range"
            key = "SIDEWAYS"
            why = (f"vol ratio {vol_ratio:.2f} inside [{th['vol_low_ratio']:.2f}, "
                   f"{th['vol_high_ratio']:.2f}] and ADX {adx_v:.1f} < {th['adx_trending']:.0f} "
                   "-> balanced, non-directional regime")

        volume_note = ""
        if abs(vol_z) >= th["vol_z_significant"]:
            volume_note = f", volume z-score {vol_z:+.2f} ({'above' if vol_z > 0 else 'below'} average)"

        labels.append(label)
        keys.append(key)
        interpretations.append(why + volume_note)
        audits.append({
            "state": state,
            "label": label,
            "regime_key": key,
            "thresholds": th,
            "vol_ratio": vol_ratio,
            "vol_tier": vol_tier,
            "trending": trending,
            "direction": direction,
            "rules": [
                {"name": r.name, "value": str(r.value), "passed": r.passed, "detail": r.detail}
                for r in rules
            ],
            "why": why,
        })

    labelled["label"] = labels
    labelled["regime_key"] = keys
    labelled["interpretation"] = interpretations
    labelled = deduplicate_labels(labelled)
    return labelled, audits


def deduplicate_labels(stats: pd.DataFrame) -> pd.DataFrame:
    """Guarantee unique labels by appending a differentiating qualifier.

    Without this, a 4-state model can legitimately produce two "Bull Trend" states and
    a probability dictionary keyed by label would silently lose probability mass.
    """
    out = stats.copy()
    counts = out["label"].value_counts()
    for base in counts[counts > 1].index:
        mask = out["label"] == base
        subset = out.loc[mask]
        qualifiers: List[str] = []
        for _, row in subset.iterrows():
            vol_ratio = row.get("vol_ratio", np.nan)
            suffix = ""
            if base in {"Bull Trend", "Bear Trend"}:
                if np.isfinite(vol_ratio) and vol_ratio >= 1.2:
                    suffix = " (High Vol)"
                elif float(row["adx"]) < 25.0:
                    suffix = " (Weak Trend)"
                else:
                    suffix = f" ({row['pct_obs']:.0%} of time)"
            elif base == "High Volatility":
                suffix = " (Trending)" if float(row["adx"]) >= 25.0 else " (Choppy)"
            elif base in {"Sideways / Range", "Low Volatility"}:
                if np.isfinite(vol_ratio) and vol_ratio <= 0.8:
                    suffix = " (Compressed)"
                else:
                    suffix = f" ({row['pct_obs']:.0%} of time)"
            else:
                suffix = f" (State {int(row['state'])})"
            qualifiers.append(suffix)
        out.loc[subset.index, "label"] = [f"{base}{q}" for q in qualifiers]

    # Final safety net: if a collision survives, append the raw state index.
    counts = out["label"].value_counts()
    for base in counts[counts > 1].index:
        out.loc[out["label"] == base, "label"] = [
            f"{base} ({int(s)})" for s in out.loc[out["label"] == base, "state"]
        ]
    return out


def build_regime_profiles(
    stats: pd.DataFrame,
    *,
    duration_unit: str = "bars (15m)",
    minutes_per_bar: float = 15.0,
) -> pd.DataFrame:
    """The presentation table required by the brief."""
    out = stats.copy()
    out["avg_duration_hours"] = out["avg_duration"] * minutes_per_bar / 60.0
    out["duration_unit"] = duration_unit
    ordered = [
        "state", "label", "regime_key", "mean_return", "median_return", "return_std",
        "annualized_vol", "atr_percent", "adx", "rsi", "trend_slope",
        "close_position_in_range", "volume_zscore", "avg_duration", "avg_duration_hours",
        "median_duration", "max_duration", "n_obs", "pct_obs", "n_spells",
        "mean_volume", "interpretation",
    ]
    ordered = [c for c in ordered if c in out.columns]
    return out.loc[:, ordered]


# ======================================================================================
# Cross-refit state alignment (keeps labels consistent)
# ======================================================================================
def _standardise_profiles(profiles: Mapping[int, Mapping[str, float]], fields: Sequence[str]) -> Tuple[np.ndarray, List[int]]:
    states = sorted(int(s) for s in profiles)
    matrix = np.array(
        [[float(profiles[s].get(f, np.nan)) for f in fields] for s in states],
        dtype="float64",
    )
    finite = np.isfinite(matrix)
    means = np.nanmean(np.where(finite, matrix, np.nan), axis=0)
    means = np.nan_to_num(means)
    stds = np.nanstd(np.where(finite, matrix, np.nan), axis=0)
    stds = np.where(np.isfinite(stds) & (stds > 0), stds, 1.0)
    matrix = np.where(finite, matrix, np.nan)
    z = (matrix - means) / stds
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    return z, states


def align_states_by_profile(
    reference: Mapping[int, Mapping[str, Any]],
    candidate: Mapping[int, Mapping[str, Any]],
    *,
    fields: Sequence[str] = (
        "mean_return", "annualized_vol", "adx", "rsi", "trend_slope",
        "close_position_in_range", "avg_duration", "pct_obs",
    ),
    n_reference: Optional[int] = None,
) -> Tuple[Dict[int, int], np.ndarray]:
    """Match ``candidate`` states to ``reference`` states (optimal assignment).

    Returns ``(mapping candidate_state -> reference_state, cost_matrix)``.

    When a walk-forward refit renumbers the states, this mapping lets us keep the
    *regime label* attached to the *same economic phenomenon* over time - without it,
    "state 0" in January and "state 0" in June are unrelated.
    """
    if not reference or not candidate:
        return {int(s): int(s) for s in candidate}, np.empty((0, 0))

    ref_z, ref_states = _standardise_profiles(reference, fields)
    cand_z, cand_states = _standardise_profiles(candidate, fields)

    if n_reference is not None and n_reference != len(ref_states):
        # Pad / trim the reference so the assignment is square.
        if n_reference < len(ref_states):
            ref_z = ref_z[:n_reference]
            ref_states = ref_states[:n_reference]
        else:
            pad = np.zeros((n_reference - len(ref_z), ref_z.shape[1]))
            ref_z = np.vstack([ref_z, pad])
            ref_states = list(ref_states) + [-1] * (n_reference - len(ref_z))

    cost = np.linalg.norm(ref_z[:, None, :] - cand_z[None, :, :], axis=2)
    row_idx, col_idx = linear_sum_assignment(cost)

    mapping: Dict[int, int] = {}
    for r, c in zip(row_idx, col_idx):
        if cand_states[c] == -1:
            continue
        mapping[int(cand_states[c])] = int(ref_states[r])
    for s in cand_states:
        mapping.setdefault(int(s), int(s))
    return mapping, cost


def apply_state_mapping(
    states: np.ndarray,
    mapping: Mapping[int, int],
    *,
    n_target: int,
) -> np.ndarray:
    """Relabel a state sequence through ``mapping``, clipping to ``[0, n_target-1]``."""
    out = np.empty_like(np.asarray(states, dtype="int64"))
    for i, s in enumerate(np.asarray(states, dtype="int64").ravel()):
        mapped = int(mapping.get(int(s), int(s)))
        out[i] = np.clip(mapped, 0, max(0, n_target - 1))
    return out


# ======================================================================================
# QuantNet payload
# ======================================================================================
def build_probability_payload(
    state: int,
    probabilities: np.ndarray,
    model,
    cfg: Optional[Config] = None,
    *,
    timestamp: Any = None,
    feature_row: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Assemble the live regime payload (per §12 and §25 of the brief)."""
    probs = np.asarray(probabilities, dtype="float64").ravel()
    labels = model.regime_labels
    keys = model.regime_keys
    by_label: Dict[str, float] = {}
    by_key: Dict[str, float] = {k: 0.0 for k in KEYS}
    for i, p in enumerate(probs):
        label = labels.get(i, f"State {i}")
        by_label[label] = by_label.get(label, 0.0) + float(p)
        key = keys.get(i, "SIDEWAYS")
        by_key[key] = by_key.get(key, 0.0) + float(p)

    order = np.argsort(probs)[::-1]
    top = int(order[0]) if probs.size else 0
    second = int(order[1]) if probs.size > 1 else -1
    confidence = float(probs[top]) if probs.size else 0.0

    payload: Dict[str, Any] = {
        "timestamp": None if timestamp is None else str(timestamp),
        "state": int(state),
        "regime": labels.get(int(state), f"State {int(state)}"),
        "regime_state": int(state),
        "regime_key": keys.get(int(state), "SIDEWAYS"),
        "regime_probability": confidence,
        "confidence": confidence,
        "probabilities": {k: float(v) for k, v in sorted(by_label.items(), key=lambda kv: -kv[1])},
        "state_probabilities": {int(i): float(p) for i, p in enumerate(probs)},
        "top_state": top,
        "second_most_likely": None if second < 0 else labels.get(second, f"State {second}"),
        "second_most_likely_probability": None if second < 0 else float(probs[second]),
    }
    for key in KEYS:
        payload[f"p_{key.lower()}"] = float(by_key.get(key, 0.0))

    if cfg is not None:
        min_conf = float(cfg.get("detection.min_confidence", 0.0))
        gap = float(cfg.get("detection.ambiguity_gap", 0.15))
    else:
        min_conf, gap = 0.0, 0.15
    margin = confidence - (float(probs[second]) if second >= 0 else 0.0)
    payload["confidence_gap"] = float(margin)
    payload["ambiguous"] = bool(margin < gap)
    payload["above_min_confidence"] = bool(confidence >= min_conf)

    if feature_row is not None:
        payload["volatility"] = _safe_float(feature_row, "realized_vol_annualized")
        payload["vol_1h"] = _safe_float(feature_row, "realized_vol_1h")
        payload["atr_percent"] = _safe_float(feature_row, "atr_percent")
        payload["trend_strength"] = _safe_float(feature_row, "adx")
        payload["rsi"] = _safe_float(feature_row, "rsi")
        payload["momentum"] = _safe_float(feature_row, "macd_histogram")
        payload["volume_zscore"] = _safe_float(feature_row, "volume_zscore")
        payload["features"] = {c: _safe_float(feature_row, c) for c in model.feature_names}

    payload["posterior_type"] = "filtered"
    payload["signal_scope"] = "live-safe (uses candles <= timestamp only)"
    return payload


def _safe_float(row: pd.Series, key: str) -> Optional[float]:
    if key in row.index:
        value = row[key]
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None
    return None
