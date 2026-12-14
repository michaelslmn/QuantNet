"""Evaluation for reversal probabilities.

Reports discrimination and calibration, not accuracy alone: precision, recall,
F1, ROC-AUC, PR-AUC, Brier, ECE, FPR, FNR, average warning lead time and
reversal detection rate.  All evaluation uses matured out-of-sample rows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .config import OUTCOME_CLASSES, TREND_CLASSES, TrendReversalSettings


def _finite(y: Any, p: Any) -> tuple[np.ndarray, np.ndarray]:
    yy = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    pp = pd.to_numeric(pd.Series(p), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(yy) & np.isfinite(pp)
    return yy[mask].astype(int), pp[mask]


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    if np.unique(y).size < 2:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y, p))
    except Exception:  # pragma: no cover - defensive
        return float("nan")


def _pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    if np.unique(y).size < 2 or y.sum() == 0:
        return float("nan")
    try:
        from sklearn.metrics import average_precision_score

        return float(average_precision_score(y, p))
    except Exception:  # pragma: no cover - defensive
        return float("nan")


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    if not len(y):
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    total = float(len(y))
    value = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            value += mask.sum() / total * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(value)


def binary_metrics(
    actual: Any,
    probability: Any,
    threshold: float,
) -> Dict[str, float]:
    """Thresholded and threshold-free binary metrics."""
    y, p = _finite(actual, probability)
    if not len(y):
        return {key: float("nan") for key in (
            "n", "base_rate", "precision", "recall", "f1", "roc_auc", "pr_auc",
            "brier", "ece", "fpr", "fnr", "accuracy",
        )}
    prediction = (p >= threshold).astype(int)
    tp = int(((prediction == 1) & (y == 1)).sum())
    fp = int(((prediction == 1) & (y == 0)).sum())
    fn = int(((prediction == 0) & (y == 1)).sum())
    tn = int(((prediction == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": float(len(y)),
        "base_rate": float(y.mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": _roc_auc(y, p),
        "pr_auc": _pr_auc(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": _ece(y, p),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fnr": float(fn / (fn + tp)) if fn + tp else 0.0,
        "accuracy": float((prediction == y).mean()),
    }


def multiclass_metrics(
    frame: pd.DataFrame,
    actual: Any,
    classes: Sequence[str] = OUTCOME_CLASSES,
    bins: int = 10,
) -> Dict[str, float]:
    y = pd.Series(actual).astype(str).to_numpy()
    p = frame.loc[:, [c for c in classes if c in frame.columns]].to_numpy(dtype=float)
    valid = np.isfinite(p).all(axis=1) & np.isin(y, classes)
    if not valid.any() or p.shape[1] == 0:
        return {"log_loss": float("nan"), "brier": float("nan"), "ece": float("nan"), "n": 0.0}
    p, y = p[valid], y[valid]
    index = {c: i for i, c in enumerate(classes)}
    yi = np.array([index[c] for c in y])
    clipped = np.clip(p, 1e-12, 1.0)
    log_loss = float(-np.mean(np.log(clipped[np.arange(len(yi)), yi])))
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(yi)), yi] = 1.0
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == yi
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.clip(np.searchsorted(edges, confidence, side="right") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = bucket == b
        if mask.any():
            ece += mask.sum() / len(y) * abs(correct[mask].mean() - confidence[mask].mean())
    return {
        "log_loss": log_loss,
        "brier": brier,
        "ece": float(ece),
        "n": float(len(y)),
    }


def reliability_frame(
    actual: Any,
    probability: Any,
    bins: int = 10,
) -> pd.DataFrame:
    y, p = _finite(actual, probability)
    if not len(y):
        return pd.DataFrame(columns=["bin", "low", "high", "count", "actual", "predicted"])
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = idx == b
        rows.append(
            {
                "bin": b,
                "low": float(edges[b]),
                "high": float(edges[b + 1]),
                "count": int(mask.sum()),
                "actual": float(y[mask].mean()) if mask.any() else np.nan,
                "predicted": float(p[mask].mean()) if mask.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _matured(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame.copy()
    if "matured" in out.columns:
        out = out[out["matured"].fillna(False).astype(bool)]
    if "actual_outcome" in out.columns:
        out = out[out["actual_outcome"].notna()]
        out["y_reversal"] = (
            out["actual_outcome"].astype(str) != "continuation"
        ).astype(int)
    return out


def evaluate_reversals(
    joined: pd.DataFrame,
    settings: TrendReversalSettings,
) -> Dict[str, pd.DataFrame]:
    """Per model / horizon / trend metrics on matured OOS rows."""
    frame = _matured(joined)
    if frame.empty:
        return {"metrics": pd.DataFrame(), "reliability": pd.DataFrame()}
    threshold = float(settings.evaluation["warning_probability"])
    rows: List[Dict[str, Any]] = []
    for (model, horizon, trend), group in frame.groupby(
        ["model", "horizon_label", "trend"], dropna=False
    ):
        binary = binary_metrics(group.get("y_reversal"), group.get("prob_reversal"), threshold)
        # A Bullish origin cannot produce to_bullish, and vice versa.  Score only
        # the classes the fitted model could actually express for this trend.
        available = [
            c
            for c in OUTCOME_CLASSES
            if f"prob_{c}" in group.columns
            and pd.to_numeric(group[f"prob_{c}"], errors="coerce").notna().any()
        ]
        prob_frame = pd.DataFrame(
            {
                name: pd.to_numeric(group.get(f"prob_{name}"), errors="coerce")
                for name in available
            },
            index=group.index,
        )
        multi = multiclass_metrics(
            prob_frame,
            group.get("actual_outcome"),
            available,
        )
        lead = pd.to_numeric(group.get("confirmation_lag_bars"), errors="coerce").dropna()
        lead = lead[group.loc[lead.index, "y_reversal"].astype(float) == 1.0] if len(lead) else lead
        rows.append(
            {
                "model": str(model),
                "horizon_label": str(horizon),
                "trend": str(trend),
                **{k: v for k, v in binary.items() if k != "n"},
                "multiclass_log_loss": multi["log_loss"],
                "multiclass_brier": multi["brier"],
                "multiclass_ece": multi["ece"],
                "avg_warning_lead_hours": (
                    float(lead.mean()) * settings.bar_minutes / 60.0 if len(lead) else np.nan
                ),
                "n_matured": int(len(group)),
            }
        )
    metrics = pd.DataFrame(rows)
    if not metrics.empty:
        metrics = metrics.sort_values(["horizon_label", "trend", "model"]).reset_index(drop=True)

    primary = frame.loc[
        (frame["model"] == frame["model"].iloc[0]) & (frame["horizon_label"] == frame["horizon_label"].iloc[0])
    ]
    reliability = reliability_frame(primary.get("y_reversal"), primary.get("prob_reversal"))
    return {"metrics": metrics, "reliability": reliability}


def warning_diagnostics(
    joined: pd.DataFrame,
    events: pd.DataFrame,
    settings: TrendReversalSettings,
) -> Dict[str, pd.DataFrame]:
    """False warnings, missed reversals and matched lead times."""
    frame = _matured(joined)
    threshold = float(settings.evaluation["warning_probability"])
    if frame.empty:
        empty = pd.DataFrame()
        return {"false_warnings": empty, "missed_reversals": empty, "matched_warnings": empty}
    warned = frame[frame["prob_reversal"] >= threshold].copy()
    false = warned[warned["actual_outcome"].astype(str) == "continuation"].copy()
    matched = warned[warned["event_id"].notna()].copy()
    if not matched.empty:
        matched["lead_hours"] = (
            pd.to_numeric(matched.get("confirmation_lag_bars"), errors="coerce")
            * settings.bar_minutes
            / 60.0
        )

    missed = pd.DataFrame()
    if events is not None and not events.empty:
        covered = set(frame.loc[frame["event_id"].notna(), "event_id"].astype(str))
        missed = events.loc[~events["event_id"].astype(str).isin(covered)].copy()
    return {
        "false_warnings": false.reset_index(drop=True),
        "missed_reversals": missed.reset_index(drop=True),
        "matched_warnings": matched.reset_index(drop=True),
    }


def detection_rate(joined: pd.DataFrame, events: pd.DataFrame) -> float:
    """Share of actual reversal events matched by at least one prediction."""
    if events is None or events.empty:
        return float("nan")
    frame = _matured(joined)
    if frame.empty or "event_id" not in frame.columns:
        return 0.0
    covered = set(frame.loc[frame["event_id"].notna(), "event_id"].astype(str))
    return float(len(covered)) / float(len(events))


def coverage_summary(joined: pd.DataFrame, settings: TrendReversalSettings) -> pd.DataFrame:
    """Actual matured counts by horizon; no coverage is fabricated."""
    if joined is None or joined.empty:
        return pd.DataFrame(columns=["horizon_label", "predictions", "matured"])
    rows: List[Dict[str, Any]] = []
    for label, group in joined.groupby("horizon_label"):
        matured = int(group["matured"].fillna(False).astype(bool).sum()) if "matured" in group else 0
        rows.append(
            {
                "horizon_label": str(label),
                "predictions": int(len(group)),
                "matured": matured,
            }
        )
    return pd.DataFrame(rows).sort_values("horizon_label").reset_index(drop=True)


def metric_documentation() -> pd.DataFrame:
    rows = [
        ("precision", "TP / (TP + FP) at the configured warning threshold"),
        ("recall", "TP / (TP + FN); also the sensitivity"),
        ("f1", "Harmonic mean of precision and recall"),
        ("roc_auc", "Ranking quality across all thresholds; NaN if one class absent"),
        ("pr_auc", "Average precision; NaN if no positive events"),
        ("brier", "Mean squared error of the calibrated probability"),
        ("ece", "Equal-width reliability-bin calibration error"),
        ("fpr", "FP / (FP + TN) at the warning threshold"),
        ("fnr", "FN / (FN + TP) at the warning threshold"),
        ("avg_warning_lead_hours", "Mean bars from warning to confirmed event, in hours"),
        ("reversal_detection_rate", "Share of actual events matched by a prediction"),
    ]
    return pd.DataFrame(rows, columns=["metric", "definition"])


__all__ = [
    "binary_metrics",
    "coverage_summary",
    "detection_rate",
    "evaluate_reversals",
    "metric_documentation",
    "multiclass_metrics",
    "reliability_frame",
    "warning_diagnostics",
]
