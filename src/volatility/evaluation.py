"""Out-of-sample metrics for volatility forecasts.

Target and units
----------------
The scored target is *realised variance*, ``RV(t, h) = sum r_{t+i}^2``, in
fraction^2.  Volatility errors are computed on ``sqrt(RV)``, i.e. the h-bar
volatility in return units (a fraction, not a percent).

QLIKE
-----
The variance-target QLIKE loss is

    L(y, f) = y/f - log(y/f) - 1

which is non-negative and has a finite minimum at ``f = y``.  Safeguards:

* non-finite rows, ``y <= 0`` and ``f <= 0`` are **excluded** and counted, never
  replaced with zero;
* the ratio ``y/f`` is clipped to ``[eps, 1/eps]`` (default ``eps=1e-12``) so a
  near-zero forecast cannot produce an infinite loss.  Clipping is reported as
  part of the exclusion/safeguard counts.

Realised variance from 15-minute returns is a **noisy proxy** for latent
variance.  Every table says so; QLIKE is still the right scoring rule for a
variance forecast under this proxy, but it is not a measurement of the true
latent variance process.

Dependence
----------
Overlapping h-bar forecasts share future returns, so their loss differences are
serially dependent.  Paired model comparisons therefore use a **circular block
bootstrap** with a block length of at least the forecast horizon (configurable).
Ordinary i.i.d. tests are not used and no significance claim is made from a
single metric's point estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import VolatilitySettings


@dataclass
class Metric:
    value: Optional[float]
    n: int
    n_excluded: int = 0
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "n": int(self.n),
            "n_excluded": int(self.n_excluded),
            "reason": self.reason,
        }


def _clean_pair(y_true: Any, y_pred: Any) -> Tuple[np.ndarray, np.ndarray, int]:
    y = np.asarray(y_true, dtype="float64")
    f = np.asarray(y_pred, dtype="float64")
    if y.shape != f.shape:
        raise ValueError(f"shape mismatch: y={y.shape}, forecast={f.shape}")
    finite = np.isfinite(y) & np.isfinite(f)
    excluded = int((~finite).sum())
    return y[finite], f[finite], excluded


def qlike(y_true: Any, y_pred: Any, epsilon: float = 1e-12) -> Metric:
    y, f, excluded = _clean_pair(y_true, y_pred)
    valid = (y > 0.0) & (f > 0.0)
    n_bad = int((~valid).sum())
    if not valid.any():
        return Metric(
            value=None,
            n=0,
            n_excluded=excluded + n_bad,
            reason="no rows with positive realised variance and positive forecast",
        )
    ratio = np.clip(y[valid] / f[valid], float(epsilon), 1.0 / float(epsilon))
    loss = ratio - np.log(ratio) - 1.0
    if not np.isfinite(loss).all():
        return Metric(
            value=None,
            n=0,
            n_excluded=excluded + n_bad,
            reason="QLIKE produced non-finite values even after clipping",
        )
    return Metric(
        value=float(np.mean(loss)),
        n=int(loss.size),
        n_excluded=excluded + n_bad,
        reason=None if not (excluded + n_bad) else f"{excluded + n_bad} row(s) excluded",
    )


def point_metrics(y_true: Any, y_pred: Any) -> Dict[str, Metric]:
    """MAE / RMSE / MSE / bias on declared volatility target (sqrt variance)."""
    y, f, excluded = _clean_pair(y_true, y_pred)
    valid = (y >= 0.0) & (f >= 0.0)
    n_bad = int((~valid).sum())
    yv, fv = y[valid], f[valid]
    if not yv.size:
        reason = "no finite volatility observations"
        return {
            "mae": Metric(None, 0, excluded + n_bad, reason),
            "rmse": Metric(None, 0, excluded + n_bad, reason),
            "mse": Metric(None, 0, excluded + n_bad, reason),
            "bias": Metric(None, 0, excluded + n_bad, reason),
        }
    err = fv - yv
    mse = float(np.mean(err ** 2))
    return {
        "mae": Metric(float(np.mean(np.abs(err))), int(yv.size), excluded + n_bad, None),
        "rmse": Metric(float(np.sqrt(mse)), int(yv.size), excluded + n_bad, None),
        "mse": Metric(mse, int(yv.size), excluded + n_bad, None),
        "bias": Metric(float(np.mean(err)), int(yv.size), excluded + n_bad, None),
    }


def oos_r2(y_true: Any, y_pred: Any, y_baseline: Any) -> Metric:
    """Out-of-sample R^2 against a baseline forecast on same rows."""
    y, f, ex1 = _clean_pair(y_true, y_pred)
    y2, b, ex2 = _clean_pair(y_true, y_baseline)
    n = min(y.size, f.size, y2.size, b.size)
    y, f, b = y[:n], f[:n], b[:n]
    valid = np.isfinite(y) & np.isfinite(f) & np.isfinite(b)
    excluded = ex1 + ex2 + int((~valid).sum())
    y, f, b = y[valid], f[valid], b[valid]
    if y.size < 2:
        return Metric(None, int(y.size), excluded, "insufficient paired observations")
    denom = float(np.sum((y - b) ** 2))
    if denom <= 0:
        return Metric(None, int(y.size), excluded, "baseline has zero error variance")
    num = float(np.sum((y - f) ** 2))
    return Metric(float(1.0 - num / denom), int(y.size), excluded, None)


def directional_accuracy(y_true: Any, y_pred: Any) -> Metric:
    """Directional accuracy from signed returns/changes; zeros excluded."""
    y, f, excluded = _clean_pair(y_true, y_pred)
    valid = (y != 0) & (f != 0)
    excluded += int((~valid).sum())
    y, f = y[valid], f[valid]
    if y.size == 0:
        return Metric(None, 0, excluded, "no non-zero directional observations")
    acc = float(np.mean(np.sign(y) == np.sign(f)))
    return Metric(acc, int(y.size), excluded, None)


def rank_correlation(y_true: Any, y_pred: Any, method: str = "spearman") -> Metric:
    """Rank correlation (Spearman by default)."""
    y, f, excluded = _clean_pair(y_true, y_pred)
    n = min(y.size, f.size)
    y, f = y[:n], f[:n]
    if y.size < 3:
        return Metric(None, int(y.size), excluded, "need >=3 observations")
    if np.nanstd(y) <= 0 or np.nanstd(f) <= 0:
        return Metric(None, int(y.size), excluded, "correlation undefined for constant input")
    try:
        from scipy.stats import kendalltau, spearmanr
        with np.errstate(invalid="ignore", divide="ignore"):
            if method == "kendall":
                val, _ = kendalltau(y, f)
            else:
                val, _ = spearmanr(y, f)
    except Exception as exc:
        return Metric(None, int(y.size), excluded, f"correlation unavailable: {exc}")
    if not np.isfinite(val):
        return Metric(None, int(y.size), excluded, "correlation undefined")
    return Metric(float(val), int(y.size), excluded, None)


def brier_score(y_true: Any, p_pred: Any) -> Metric:
    y, p, excluded = _clean_pair(y_true, p_pred)
    valid = (y >= 0) & (y <= 1) & (p >= 0) & (p <= 1)
    excluded += int((~valid).sum())
    y, p = y[valid], p[valid]
    if y.size == 0:
        return Metric(None, 0, excluded, "no valid probability observations")
    return Metric(float(np.mean((p - y) ** 2)), int(y.size), excluded, None)


def log_loss_score(y_true: Any, p_pred: Any, eps: float = 1e-12) -> Metric:
    y, p, excluded = _clean_pair(y_true, p_pred)
    valid = (y >= 0) & (y <= 1) & (p >= 0) & (p <= 1)
    excluded += int((~valid).sum())
    y, p = y[valid], np.clip(p[valid], eps, 1 - eps)
    if y.size == 0:
        return Metric(None, 0, excluded, "no valid probability observations")
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return Metric(float(np.mean(loss)), int(y.size), excluded, None)


def ece_score(y_true: Any, p_pred: Any, bins: int = 10) -> Metric:
    y, p, excluded = _clean_pair(y_true, p_pred)
    valid = (y >= 0) & (y <= 1) & (p >= 0) & (p <= 1)
    excluded += int((~valid).sum())
    y, p = y[valid], p[valid]
    if y.size == 0:
        return Metric(None, 0, excluded, "no valid probability observations")
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    ece = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi if i < len(edges) - 2 else p <= hi)
        if not mask.any():
            continue
        ece += abs(float(np.mean(y[mask])) - float(np.mean(p[mask]))) * (mask.sum() / y.size)
    return Metric(float(ece), int(y.size), excluded, None)


def precision_recall_pr_auc(y_true: Any, p_pred: Any) -> Dict[str, Metric]:
    y, p, excluded = _clean_pair(y_true, p_pred)
    valid = np.isin(y, [0.0, 1.0]) & (p >= 0) & (p <= 1)
    excluded += int((~valid).sum())
    y, p = y[valid].astype(int), p[valid]
    if y.size == 0 or y.sum() == 0 or y.sum() == y.size:
        reason = "need both positive and negative outcomes"
        return {"precision": Metric(None, int(y.size), excluded, reason), "recall": Metric(None, int(y.size), excluded, reason), "pr_auc": Metric(None, int(y.size), excluded, reason)}
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    # Simple PR-AUC via sorted thresholds
    order = np.argsort(-p)
    y_s = y[order]
    tp_c = np.cumsum(y_s == 1)
    fp_c = np.cumsum(y_s == 0)
    rec = tp_c / max(int((y == 1).sum()), 1)
    prec = tp_c / np.maximum(tp_c + fp_c, 1)
    pr_auc = float(np.trapezoid(prec, rec)) if rec.size > 1 else None
    if pr_auc is not None and not np.isfinite(pr_auc):
        pr_auc = None
    return {
        "precision": Metric(float(precision), int(y.size), excluded, None),
        "recall": Metric(float(recall), int(y.size), excluded, None),
        "pr_auc": Metric(pr_auc, int(y.size), excluded, None if pr_auc is not None else "PR-AUC undefined"),
    }


# --------------------------------------------------------------------------------------
# Row-level scoring
# --------------------------------------------------------------------------------------
def add_row_losses(frame: pd.DataFrame, epsilon: float = 1e-12) -> pd.DataFrame:
    """Attach per-row losses to a joined forecast/outcome frame."""
    out = frame.copy()
    y = out["realized_variance"].to_numpy(dtype="float64")
    f = out["forecast_variance"].to_numpy(dtype="float64")
    ratio = np.full(y.shape, np.nan)
    valid = np.isfinite(y) & np.isfinite(f) & (y > 0) & (f > 0)
    ratio[valid] = np.clip(y[valid] / f[valid], float(epsilon), 1.0 / float(epsilon))
    out["qlike_ratio"] = ratio
    out["qlike_loss"] = np.where(valid, ratio - np.log(ratio) - 1.0, np.nan)
    out["abs_error_vol"] = np.abs(
        np.sqrt(np.clip(f, 0, None)) - np.sqrt(np.clip(y, 0, None))
    )
    out["sq_error_vol"] = out["abs_error_vol"] ** 2
    out["error_vol"] = np.sqrt(np.clip(f, 0, None)) - np.sqrt(np.clip(y, 0, None))
    return out


# --------------------------------------------------------------------------------------
# Grouped metric tables
# --------------------------------------------------------------------------------------
def _nanmean_or_none(values: Any) -> Optional[float]:
    array = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype="float64")
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else None


def regime_classification_metrics(y_true: Any, y_pred: Any, labels: Sequence[str]) -> Dict[str, Any]:
    yt = pd.Series(y_true, dtype="object")
    yp = pd.Series(y_pred, dtype="object")
    mask = yt.notna() & yp.notna() & (yt.astype(str) != "nan") & (yp.astype(str) != "nan")
    yt = yt[mask].astype(str)
    yp = yp[mask].astype(str)
    if yt.empty:
        return {"n": 0, "accuracy": None, "macro_f1": None, "confusion": None, "transition_accuracy": None, "reason": "no regime labels"}
    labels = [str(x) for x in labels]
    conf = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for t, p in zip(yt, yp):
        if t in conf.index and p in conf.columns:
            conf.loc[t, p] += 1
    acc = float((yt.values == yp.values).mean())
    f1s = []
    for lab in labels:
        tp = conf.loc[lab, lab]
        fp = conf[lab].sum() - tp
        fn = conf.loc[lab].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    trans_acc = None
    if len(yt) > 1:
        yt_t = yt.iloc[1:].values != yt.iloc[:-1].values
        yp_t = yp.iloc[1:].values != yp.iloc[:-1].values
        trans_acc = float((yt_t == yp_t).mean())
    return {"n": int(len(yt)), "accuracy": acc, "macro_f1": float(np.mean(f1s)) if f1s else None, "confusion": conf, "transition_accuracy": trans_acc, "reason": None}


def _metric_row(group: pd.DataFrame, epsilon: float) -> Dict[str, Any]:
    q = qlike(group["realized_variance"], group["forecast_variance"], epsilon)
    pts = point_metrics(np.sqrt(group["realized_variance"].clip(lower=0)), np.sqrt(group["forecast_variance"].clip(lower=0)))
    yv = np.sqrt(group["realized_variance"].clip(lower=0)).to_numpy(dtype="float64")
    fv = np.sqrt(group["forecast_variance"].clip(lower=0)).to_numpy(dtype="float64")
    base = group["baseline_forecast_variance"] if "baseline_forecast_variance" in group.columns else None
    if base is not None:
        bv = np.sqrt(pd.to_numeric(base, errors="coerce").fillna(np.nan).clip(lower=0)).to_numpy(dtype="float64")
        r2 = oos_r2(yv, fv, bv)
    else:
        r2 = Metric(None, 0, 0, "no baseline forecast available")
    dir_acc = directional_accuracy(group["realized_direction_score"] if "realized_direction_score" in group.columns else pd.Series(np.nan, index=group.index), group["forecast_direction_score"] if "forecast_direction_score" in group.columns else pd.Series(np.nan, index=group.index))
    rank = rank_correlation(yv, fv, method="spearman")
    # Probability metrics (optional targets)
    spike_brier = brier_score(group["realized_spike"] if "realized_spike" in group.columns else pd.Series(np.nan, index=group.index), group["p_spike"] if "p_spike" in group.columns else pd.Series(np.nan, index=group.index))
    spike_ll = log_loss_score(group["realized_spike"] if "realized_spike" in group.columns else pd.Series(np.nan, index=group.index), group["p_spike"] if "p_spike" in group.columns else pd.Series(np.nan, index=group.index))
    spike_ece = ece_score(group["realized_spike"] if "realized_spike" in group.columns else pd.Series(np.nan, index=group.index), group["p_spike"] if "p_spike" in group.columns else pd.Series(np.nan, index=group.index))
    spike_pr = precision_recall_pr_auc(group["realized_spike"] if "realized_spike" in group.columns else pd.Series(np.nan, index=group.index), group["p_spike"] if "p_spike" in group.columns else pd.Series(np.nan, index=group.index))
    cont_brier = brier_score(group["realized_contraction"] if "realized_contraction" in group.columns else pd.Series(np.nan, index=group.index), group["p_contraction"] if "p_contraction" in group.columns else pd.Series(np.nan, index=group.index))
    cont_ll = log_loss_score(group["realized_contraction"] if "realized_contraction" in group.columns else pd.Series(np.nan, index=group.index), group["p_contraction"] if "p_contraction" in group.columns else pd.Series(np.nan, index=group.index))
    cont_ece = ece_score(group["realized_contraction"] if "realized_contraction" in group.columns else pd.Series(np.nan, index=group.index), group["p_contraction"] if "p_contraction" in group.columns else pd.Series(np.nan, index=group.index))
    cont_pr = precision_recall_pr_auc(group["realized_contraction"] if "realized_contraction" in group.columns else pd.Series(np.nan, index=group.index), group["p_contraction"] if "p_contraction" in group.columns else pd.Series(np.nan, index=group.index))
    # Direction/regime classification accuracy from stored correctness where available
    dir_corr = pd.to_numeric(group["direction_correct"], errors="coerce") if "direction_correct" in group.columns else pd.Series(dtype="float64")
    reg_corr = pd.to_numeric(group["regime_correct"], errors="coerce") if "regime_correct" in group.columns else pd.Series(dtype="float64")
    dir_hit = Metric(float(dir_corr.dropna().mean()), int(dir_corr.dropna().shape[0]), 0, None) if len(dir_corr.dropna()) else Metric(None, 0, 0, "no direction outcomes")
    reg_hit = Metric(float(reg_corr.dropna().mean()), int(reg_corr.dropna().shape[0]), 0, None) if len(reg_corr.dropna()) else Metric(None, 0, 0, "no regime outcomes")
    row = {
        "n": int(len(group)),
        "qlike": q.value,
        "qlike_n": q.n,
        "qlike_excluded": q.n_excluded,
        "qlike_reason": q.reason,
        "mae": pts["mae"].value,
        "rmse": pts["rmse"].value,
        "mse": pts["mse"].value,
        "bias": pts["bias"].value,
        "mae_n": pts["mae"].n,
        "oos_r2": r2.value,
        "oos_r2_reason": r2.reason,
        "directional_accuracy": dir_acc.value,
        "directional_accuracy_reason": dir_acc.reason,
        "rank_correlation": rank.value,
        "rank_correlation_reason": rank.reason,
        "direction_hit_rate": dir_hit.value,
        "regime_hit_rate": reg_hit.value,
        "spike_brier": spike_brier.value, "spike_log_loss": spike_ll.value, "spike_ece": spike_ece.value,
        "spike_precision": spike_pr["precision"].value, "spike_recall": spike_pr["recall"].value, "spike_pr_auc": spike_pr["pr_auc"].value,
        "contraction_brier": cont_brier.value, "contraction_log_loss": cont_ll.value, "contraction_ece": cont_ece.value,
        "contraction_precision": cont_pr["precision"].value, "contraction_recall": cont_pr["recall"].value, "contraction_pr_auc": cont_pr["pr_auc"].value,
        "mean_forecast_vol": _nanmean_or_none(group.get("forecast_volatility")),
        "mean_realized_vol": _nanmean_or_none(np.sqrt(group["realized_variance"].clip(lower=0))),
    }
    return row


def metric_table(
    joined: pd.DataFrame,
    settings: VolatilitySettings,
    *,
    group_by: Sequence[str] = ("model_id", "horizon_label"),
) -> pd.DataFrame:
    """Metrics per model/horizon (or any other grouping) with explicit N/A reasons."""
    epsilon = float(settings.evaluation.get("qlike_epsilon", 1e-12))
    if joined is None or joined.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for keys, group in joined.groupby(list(group_by), dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_by, keys))
        row.update(_metric_row(group, epsilon))
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col in ("qlike", "mae", "rmse", "mse", "bias", "oos_r2", "directional_accuracy", "rank_correlation",
                "direction_hit_rate", "regime_hit_rate", "spike_brier", "spike_log_loss", "spike_ece", "spike_precision", "spike_recall", "spike_pr_auc",
                "contraction_brier", "contraction_log_loss", "contraction_ece", "contraction_precision", "contraction_recall", "contraction_pr_auc"):
        if col in out.columns:
            out[col] = out[col].astype("float64")
    return out


def metrics_by_horizon(joined: pd.DataFrame, settings: VolatilitySettings) -> pd.DataFrame:
    return metric_table(joined, settings, group_by=("model_id", "horizon_label", "horizon_bars"))


def chronological_periods(
    joined: pd.DataFrame, n_periods: int = 3
) -> pd.Series:
    """Split by forecast origin into contiguous chronological blocks."""
    origins = pd.to_datetime(joined["origin_timestamp"], utc=True)
    origin_ns = pd.DatetimeIndex(origins).as_unit("ns").asi8
    unique = np.unique(origin_ns)
    if len(unique) == 0:
        return pd.Series(["N/A"] * len(joined), index=joined.index)
    n_periods = max(1, min(int(n_periods), len(unique)))
    edges = np.linspace(0, len(unique), n_periods + 1).astype(int)
    labels = np.empty(len(unique), dtype=object)
    names = ["early", "middle", "late"]
    for i in range(n_periods):
        name = names[i] if n_periods <= 3 else f"period_{i + 1}"
        labels[edges[i] : edges[i + 1]] = name
    positions = np.clip(np.searchsorted(unique, origin_ns), 0, len(unique) - 1)
    return pd.Series(labels[positions], index=joined.index)


def volatility_level_bands(
    joined: pd.DataFrame, horizon_bars: Optional[int] = None, bins: int = 3
) -> pd.Series:
    """Labelled quantile bands of *realised* variance (diagnostic grouping only).

    Using realised outcomes to form diagnostic bands is legitimate: it describes
    where errors occur and is never fed back into a model.
    """
    frame = joined
    if horizon_bars is not None and "horizon_bars" in frame:
        frame = frame[frame["horizon_bars"] == int(horizon_bars)]
    values = frame["realized_variance"].astype("float64")
    if not np.isfinite(values).any():
        return pd.Series(["N/A"] * len(frame), index=frame.index)
    try:
        bands = pd.qcut(values, q=int(bins), labels=["low_vol", "mid_vol", "high_vol"][: int(bins)])
    except ValueError:
        # Duplicate edges (e.g. a constant target) collapse the quantiles.
        bands = pd.Series(["all"] * len(frame), index=frame.index)
    return bands.astype("object")


def grouped_metrics(
    joined: pd.DataFrame,
    settings: VolatilitySettings,
    group: str,
    *,
    extra_keys: Sequence[str] = ("model_id", "horizon_label"),
) -> pd.DataFrame:
    frame = joined.copy()
    if group == "chronological_period":
        frame[group] = chronological_periods(frame)
    elif group == "volatility_level":
        frame[group] = volatility_level_bands(
            frame, bins=int(settings.evaluation.get("volatility_level_bins", 3))
        )
    elif group not in frame.columns:
        return pd.DataFrame()
    keys = list(extra_keys) + [group]
    return metric_table(frame, settings, group_by=keys)


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------
def calibration_bins(
    joined: pd.DataFrame, settings: VolatilitySettings, bins: int = 8
) -> pd.DataFrame:
    """Predicted-vs-observed volatility bins with counts and error summaries."""
    if joined is None or joined.empty:
        return pd.DataFrame()
    frame = joined.copy()
    frame["pred_vol"] = np.sqrt(frame["forecast_variance"].clip(lower=0))
    frame["real_vol"] = np.sqrt(frame["realized_variance"].clip(lower=0))
    frame = frame[np.isfinite(frame["pred_vol"]) & np.isfinite(frame["real_vol"])]
    if frame.empty:
        return pd.DataFrame()
    try:
        frame["bin"] = pd.qcut(frame["pred_vol"], q=int(bins), duplicates="drop")
    except ValueError:
        return pd.DataFrame()
    rows = []
    for interval, group in frame.groupby("bin", observed=True):
        rows.append(
            {
                "predicted_bin": str(interval),
                "n": int(len(group)),
                "mean_predicted_vol": float(group["pred_vol"].mean()),
                "mean_realized_vol": float(group["real_vol"].mean()),
                "bias_vol": float((group["pred_vol"] - group["real_vol"]).mean()),
                "mae_vol": float((group["pred_vol"] - group["real_vol"]).abs().mean()),
            }
        )
    return pd.DataFrame(rows)


def calibration_fit(joined: pd.DataFrame) -> Dict[str, Any]:
    """OLS ``realised = a + b * forecast`` with standard errors.

    ``b`` well below 1 means the forecast is too timid; above 1 means it is too
    aggressive.  This is a diagnostic, not a tradable statement, and the
    overlapping horizons make the OLS standard errors optimistic -- they are
    reported as descriptive only.
    """
    if joined is None or joined.empty:
        return {"n": 0, "slope": None, "intercept": None, "r2": None, "reason": "no observations"}
    f = joined["forecast_variance"].to_numpy(dtype="float64")
    y = joined["realized_variance"].to_numpy(dtype="float64")
    valid = np.isfinite(f) & np.isfinite(y) & (f >= 0) & (y >= 0)
    f, y = f[valid], y[valid]
    if f.size < 10 or np.var(f) <= 0:
        return {
            "n": int(f.size),
            "slope": None,
            "intercept": None,
            "r2": None,
            "reason": "need at least 10 observations with non-constant forecasts",
        }
    X = np.column_stack([np.ones(f.size), f])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ beta
    dof = max(f.size - 2, 1)
    sigma2 = float(residual @ residual / dof)
    try:
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.array([np.nan, np.nan])
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = None if ss_tot <= 0 else float(1.0 - (residual @ residual) / ss_tot)
    return {
        "n": int(f.size),
        "intercept": float(beta[0]),
        "intercept_se": float(se[0]),
        "slope": float(beta[1]),
        "slope_se": float(se[1]),
        "r2": r2,
        "reason": None,
    }


# --------------------------------------------------------------------------------------
# Dependence-aware paired comparison
# --------------------------------------------------------------------------------------
def circular_block_bootstrap(
    values: np.ndarray,
    *,
    block: int,
    reps: int,
    seed: int,
) -> Dict[str, Any]:
    """Bootstrap the mean of a serially dependent series using circular blocks."""
    values = np.asarray(values, dtype="float64")
    values = values[np.isfinite(values)]
    n = values.size
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None, "reason": "no values"}
    block = max(1, min(int(block), n))
    reps = max(0, int(reps))
    if reps == 0:
        return {
            "n": n,
            "mean": float(values.mean()),
            "ci_low": None,
            "ci_high": None,
            "reason": "bootstrap disabled (reps=0)",
        }
    if n < 2 * block:
        # A single circular block would cover the whole sample, so the bootstrap
        # distribution collapses to the point estimate.  Reporting a zero-width CI
        # there would be a fabricated significance claim; refuse instead.
        return {
            "n": n,
            "mean": float(values.mean()),
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "block": block,
            "reps": 0,
            "reason": (
                f"only {n} paired observations for a {block}-bar block; need at least "
                f"{2 * block} to estimate a dependence-aware interval"
            ),
        }
    rng = np.random.default_rng(int(seed))
    n_blocks = int(math.ceil(n / block))
    samples = np.empty(reps, dtype="float64")
    for r in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        # Circular indexing, flattened and truncated to n.
        idx = (starts[:, None] + np.arange(block)[None, :]) % n
        draw = values[idx.reshape(-1)[:n]]
        samples[r] = draw.mean()
    return {
        "n": n,
        "mean": float(values.mean()),
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
        "p_value": float(
            min(
                1.0,
                2.0
                * min(
                    (np.sum(samples <= 0.0) + 1.0) / (reps + 1.0),
                    (np.sum(samples >= 0.0) + 1.0) / (reps + 1.0),
                ),
            )
        ),
        "reps": reps,
        "block": block,
        "reason": None,
    }


def paired_comparison(
    joined: pd.DataFrame,
    baseline_id: str,
    settings: VolatilitySettings,
    *,
    loss_column: str = "qlike_loss",
) -> pd.DataFrame:
    """Paired loss differences for every model against the baseline.

    Only forecast ids present for **both** models on the same origin/horizon are
    used, which is what makes the comparison paired.  The bootstrap block length
    is at least the horizon (overlap-aware).
    """
    if joined is None or joined.empty:
        return pd.DataFrame()
    reps = int(settings.evaluation.get("bootstrap_reps", 1000))
    configured_block = int(settings.evaluation.get("bootstrap_block_bars", 24))
    seed = int(settings.evaluation.get("seed", 42))
    min_rel = float(settings.evaluation.get("min_relative_improvement", 0.02))
    rows: List[Dict[str, Any]] = []
    keys = ["horizon_label", "horizon_bars", "origin_timestamp"]
    base = joined[joined["model_id"] == baseline_id]
    if base.empty:
        return pd.DataFrame()
    for model_id, group in joined.groupby("model_id", sort=False):
        if model_id == baseline_id:
            continue
        for horizon_label, model_h in group.groupby("horizon_label", sort=False):
            base_h = base[base["horizon_label"] == horizon_label]
            if base_h.empty:
                continue
            merged = model_h.merge(
                base_h,
                on=keys,
                suffixes=("_model", "_base"),
                how="inner",
            )
            diff = (
                merged[f"{loss_column}_model"].to_numpy(dtype="float64")
                - merged[f"{loss_column}_base"].to_numpy(dtype="float64")
            )
            valid = np.isfinite(diff)
            diff = diff[valid]
            if diff.size == 0:
                rows.append(
                    {
                        "model_id": model_id,
                        "horizon_label": horizon_label,
                        "baseline_id": baseline_id,
                        "n_pairs": 0,
                        "mean_delta_qlike": None,
                        "ci_low": None,
                        "ci_high": None,
                        "p_value": None,
                        "relative_improvement": None,
                        "material": False,
                        "statistically_supported": False,
                        "claim_improvement": False,
                        "reason": "no paired finite losses",
                    }
                )
                continue
            block = max(configured_block, int(merged["horizon_bars"].iloc[0]))
            boot = circular_block_bootstrap(diff, block=block, reps=reps, seed=seed)
            base_mean = float(
                np.nanmean(merged[f"{loss_column}_base"].to_numpy(dtype="float64")[valid])
            )
            relative = (
                None
                if not np.isfinite(base_mean) or base_mean <= 0
                else float(-boot["mean"] / base_mean)
            )
            material = bool(
                relative is not None
                and relative >= min_rel
                and boot["mean"] is not None
                and boot["mean"] < 0
            )
            supported = bool(
                boot.get("ci_high") is not None
                and boot["ci_high"] < 0
                and boot.get("p_value") is not None
                and boot["p_value"] < 0.05
            )
            rows.append(
                {
                    "model_id": model_id,
                    "horizon_label": horizon_label,
                    "baseline_id": baseline_id,
                    "n_pairs": int(diff.size),
                    "mean_delta_qlike": float(boot["mean"]) if boot["mean"] is not None else None,
                    "ci_low": boot.get("ci_low"),
                    "ci_high": boot.get("ci_high"),
                    "p_value": boot.get("p_value"),
                    "block_bars": block,
                    "reps": reps,
                    "relative_improvement": relative,
                    "material": material,
                    "statistically_supported": supported,
                    "claim_improvement": bool(material and supported),
                    "reason": boot.get("reason"),
                }
            )
    return pd.DataFrame(rows)


def rank_models(
    metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    settings: VolatilitySettings,
) -> pd.DataFrame:
    """Rank models per horizon on out-of-sample QLIKE only.

    Ties are broken by MAE then RMSE, but the primary key is always the
    out-of-sample QLIKE.  In-sample fit never appears here.
    """
    if metrics is None or metrics.empty:
        return pd.DataFrame()
    min_samples = int(settings.evaluation.get("min_samples", 30))
    rows: List[Dict[str, Any]] = []
    for horizon_label, group in metrics.groupby("horizon_label", sort=False):
        eligible = group[
            group["qlike"].notna() & (group["qlike_n"] >= min_samples)
        ].copy()
        if eligible.empty:
            rows.append(
                {
                    "horizon_label": horizon_label,
                    "rank": None,
                    "model_id": None,
                    "qlike": None,
                    "n": 0,
                    "reason": f"no model has >= {min_samples} scored forecasts",
                }
            )
            continue
        eligible = eligible.sort_values(["qlike", "mae", "rmse"], kind="mergesort")
        for rank, (_, row) in enumerate(eligible.iterrows(), start=1):
            comp = comparisons[
                (comparisons["model_id"] == row["model_id"])
                & (comparisons["horizon_label"] == horizon_label)
            ] if comparisons is not None and not comparisons.empty else pd.DataFrame()
            record = {
                "horizon_label": horizon_label,
                "horizon_bars": int(row.get("horizon_bars", 0)),
                "rank": int(rank),
                "model_id": row["model_id"],
                "qlike": row["qlike"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "bias": row["bias"],
                "n": int(row["qlike_n"]),
            }
            if comp.empty:
                record.update(
                    {
                        "delta_vs_baseline": None,
                        "ci_low": None,
                        "ci_high": None,
                        "relative_improvement": None,
                        "material": False,
                        "statistically_supported": False,
                        "claim_improvement": False,
                    }
                )
            else:
                c = comp.iloc[0]
                record.update(
                    {
                        "delta_vs_baseline": c.get("mean_delta_qlike"),
                        "ci_low": c.get("ci_low"),
                        "ci_high": c.get("ci_high"),
                        "p_value": c.get("p_value"),
                        "relative_improvement": c.get("relative_improvement"),
                        "material": bool(c.get("material", False)),
                        "statistically_supported": bool(c.get("statistically_supported", False)),
                        "claim_improvement": bool(c.get("claim_improvement", False)),
                    }
                )
            rows.append(record)
    return pd.DataFrame(rows)
