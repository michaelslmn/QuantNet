"Evaluation helpers for market-structure forecasts."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _safe_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y_true).astype(float)
    s = np.asarray(score).astype(float)
    mask = np.isfinite(y) & np.isfinite(s)
    y, s = y[mask], s[mask]
    if len(y) < 10 or len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(s)) + 1
    pos = y == 1
    n_pos = pos.sum(); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def classification_metrics(df: pd.DataFrame, prob_col="pred_proba", y_col="actual_value") -> Dict[str, float]:
    if df.empty:
        return {"n": 0, "brier": np.nan, "log_loss": np.nan, "auc": np.nan, "hit_rate": np.nan, "base_rate": np.nan}
    y = pd.to_numeric(df[y_col], errors="coerce")
    p = pd.to_numeric(df[prob_col], errors="coerce")
    m = y.isin([0.0, 1.0]) & p.between(0, 1)
    y = y[m].astype(float).to_numpy(); p = p[m].astype(float).to_numpy()
    n = len(y)
    if n == 0:
        return {"n": 0, "brier": np.nan, "log_loss": np.nan, "auc": np.nan, "hit_rate": np.nan, "base_rate": np.nan}
    return {
        "n": int(n), "brier": brier(y, p), "log_loss": log_loss(y, p), "auc": _safe_auc(y, p),
        "hit_rate": float(np.mean(((p >= 0.5).astype(float) == y).astype(float))),
        "base_rate": float(np.mean(y)),
    }


def regression_metrics(df: pd.DataFrame, pred_col="pred_value", y_col="actual_value") -> Dict[str, float]:
    if df.empty:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan}
    y = pd.to_numeric(df[y_col], errors="coerce")
    p = pd.to_numeric(df[pred_col], errors="coerce")
    m = y.notna() & p.notna()
    y = y[m].astype(float).to_numpy(); p = p[m].astype(float).to_numpy()
    n = len(y)
    if n == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan}
    err = p - y
    return {"n": int(n), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))), "bias": float(np.mean(err))}


def score_frame(joined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if joined is None or joined.empty:
        return pd.DataFrame(rows)
    j = joined.copy()
    j["actual_value"] = pd.to_numeric(j.get("actual_value"), errors="coerce")
    j = j[j["actual_value"].notna()].copy()
    for (task, horizon, model), g in j.groupby(["task", "horizon_label", "model"], dropna=False):
        kind = "classification" if task not in ("time_to_target", "time_to_reversal") else "regression"
        m = classification_metrics(g) if kind == "classification" else regression_metrics(g)
        m.update({"task": task, "horizon_label": horizon, "model": model, "kind": kind})
        rows.append(m)
    return pd.DataFrame(rows)


def score_by_group(joined: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    if joined is None or joined.empty or group_col not in joined.columns:
        return pd.DataFrame()
    j = joined.copy()
    j["actual_value"] = pd.to_numeric(j.get("actual_value"), errors="coerce")
    j = j[j["actual_value"].notna()].copy()
    for (task, horizon, model, grp), g in j.groupby(["task", "horizon_label", "model", group_col], dropna=False):
        kind = "classification" if task not in ("time_to_target", "time_to_reversal") else "regression"
        m = classification_metrics(g) if kind == "classification" else regression_metrics(g)
        m.update({"task": task, "horizon_label": horizon, "model": model, "kind": kind, group_col: grp})
        rows.append(m)
    return pd.DataFrame(rows)


def calibration_table(joined: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    rows = []
    if joined is None or joined.empty:
        return pd.DataFrame()
    j = joined.copy()
    j["actual_value"] = pd.to_numeric(j.get("actual_value"), errors="coerce")
    j["pred_proba"] = pd.to_numeric(j.get("pred_proba"), errors="coerce")
    j = j[j["actual_value"].isin([0.0, 1.0]) & j["pred_proba"].between(0, 1)].copy()
    if j.empty:
        return pd.DataFrame()
    j["bin"] = np.floor(j["pred_proba"] * n_bins).clip(0, n_bins - 1).astype(int)
    for (task, horizon, model, b), g in j.groupby(["task", "horizon_label", "model", "bin"], dropna=False):
        rows.append({
            "task": task, "horizon_label": horizon, "model": model, "bin": int(b), "n": int(len(g)),
            "mean_pred": float(g["pred_proba"].mean()), "event_rate": float(g["actual_value"].mean()),
            "gap": float(g["actual_value"].mean() - g["pred_proba"].mean()),
        })
    return pd.DataFrame(rows)


def bootstrap_ci(values, *, n_boot: int = 200, block: int = 10, seed: int = 42) -> Dict[str, float]:
    x = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) < 10:
        return {"mean": float(np.mean(x)) if len(x) else np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": int(len(x))}
    rng = np.random.default_rng(seed)
    n = len(x)
    stats = []
    for _ in range(int(n_boot)):
        idx = []
        while len(idx) < n:
            start = int(rng.integers(0, n))
            idx.extend(range(start, min(start + block, n)))
        sample = x[np.array(idx[:n])]
        stats.append(float(np.mean(sample)))
    arr = np.array(stats)
    return {"mean": float(np.mean(x)), "ci_low": float(np.quantile(arr, 0.05)), "ci_high": float(np.quantile(arr, 0.95)), "n": int(n)}


def score_with_ci(joined: pd.DataFrame, *, n_boot: int = 200, block: int = 10) -> pd.DataFrame:
    rows = []
    if joined is None or joined.empty:
        return pd.DataFrame()
    j = joined.copy()
    j["actual_value"] = pd.to_numeric(j.get("actual_value"), errors="coerce")
    j = j[j["actual_value"].notna()].copy()
    for (task, horizon, model), g in j.groupby(["task", "horizon_label", "model"], dropna=False):
        kind = "classification" if task not in ("time_to_target", "time_to_reversal") else "regression"
        base = classification_metrics(g) if kind == "classification" else regression_metrics(g)
        row = {"task": task, "horizon_label": horizon, "model": model, "kind": kind, **base}
        if kind == "classification" and len(g) >= 20:
            p = pd.to_numeric(g["pred_proba"], errors="coerce"); y = pd.to_numeric(g["actual_value"], errors="coerce")
            m = y.isin([0, 1]) & p.between(0, 1)
            ci = bootstrap_ci(((p[m] - y[m]) ** 2), n_boot=n_boot, block=block)
            row["brier_ci_low"] = ci["ci_low"]; row["brier_ci_high"] = ci["ci_high"]
        elif kind == "regression" and len(g) >= 20:
            e = (pd.to_numeric(g["pred_value"], errors="coerce") - pd.to_numeric(g["actual_value"], errors="coerce")).abs()
            ci = bootstrap_ci(e, n_boot=n_boot, block=block)
            row["mae_ci_low"] = ci["ci_low"]; row["mae_ci_high"] = ci["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)
