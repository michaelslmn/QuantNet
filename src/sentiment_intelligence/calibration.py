"""Calibration helpers for probabilistic sentiment forecasts."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, precision_recall_curve, roc_auc_score


def calibration_metrics(y: pd.Series, p: pd.Series, bins: int = 10) -> Dict[str, float]:
    y = pd.to_numeric(y, errors="coerce").dropna()
    p = pd.to_numeric(p, errors="coerce").reindex(y.index).dropna()
    y = y.reindex(p.index).astype(int)
    empty = {"n": int(len(y)), "brier": np.nan, "log_loss": np.nan,
             "ece": np.nan, "roc_auc": np.nan, "pr_auc": np.nan}
    if p.empty or y.nunique() < 2:
        return empty
    try:
        brier = float(brier_score_loss(y, p))
    except Exception:
        brier = np.nan
    try:
        ll = float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1]))
    except Exception:
        ll = np.nan
    # Ranking/calibration-curve diagnostics need enough samples to be meaningful.
    if len(y) < 10:
        return {**empty, "n": int(len(y)), "brier": brier, "log_loss": ll}
    try:
        prob_true, prob_pred = calibration_curve(
            y, p, n_bins=min(bins, max(2, len(y) // 5)), strategy="quantile"
        )
        ece = float(np.mean(np.abs(prob_true - prob_pred)))
    except Exception:
        ece = np.nan
    try:
        auc = float(roc_auc_score(y, p)) if y.nunique() > 1 else np.nan
    except Exception:
        auc = np.nan
    try:
        precision, recall, _ = precision_recall_curve(y, p)
        pr_auc = float(np.trapz(precision, recall))
    except Exception:
        pr_auc = np.nan
    return {
        "n": int(len(y)), "brier": brier, "log_loss": ll,
        "ece": ece, "roc_auc": auc, "pr_auc": pr_auc,
    }
