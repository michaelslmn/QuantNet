"""Evaluation metrics for liquidity intelligence forecasts."""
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
        return {"n": 0, "roc_auc": np.nan, "pr_auc": np.nan, "brier": np.nan, "log_loss": np.nan, "calibration_error": np.nan, "precision": np.nan, "recall": np.nan}
    y = pd.to_numeric(df[y_col], errors="coerce")
    p = pd.to_numeric(df[prob_col], errors="coerce")
    m = y.isin([0,1]) & p.notna()
    yv = y[m].astype(int).to_numpy(); pv = p[m].astype(float).to_numpy()
    if len(yv) == 0:
        return {"n": 0, "roc_auc": np.nan, "pr_auc": np.nan, "brier": np.nan, "log_loss": np.nan, "calibration_error": np.nan, "precision": np.nan, "recall": np.nan}
    pred = (pv >= 0.5).astype(int)
    tp = int(((pred==1)&(yv==1)).sum()); fp = int(((pred==1)&(yv==0)).sum()); fn = int(((pred==0)&(yv==1)).sum())
    precision = tp/(tp+fp) if (tp+fp)>0 else float('nan')
    recall = tp/(tp+fn) if (tp+fn)>0 else float('nan')
    # PR-AUC approx via precision-recall at thresholds
    try:
        thresholds = np.unique(np.clip(pv,0,1))
        prs = []
        recs = []
        for t in np.linspace(0,1,50):
            prd=(pv>=t).astype(int)
            tp2=((prd==1)&(yv==1)).sum(); fp2=((prd==1)&(yv==0)).sum(); fn2=((prd==0)&(yv==1)).sum()
            prs.append(tp2/(tp2+fp2) if (tp2+fp2)>0 else 1.0)
            recs.append(tp2/(tp2+fn2) if (tp2+fn2)>0 else 0.0)
        order=np.argsort(recs)
        pr_auc=float(np.trapz(np.array(prs)[order], np.array(recs)[order])) if len(recs)>1 else float('nan')
    except Exception:
        pr_auc=float('nan')
    # calibration error (ECE-like)
    try:
        bins = np.linspace(0,1,11)
        inds = np.digitize(pv, bins)-1
        ece=0.0; total=len(pv)
        for b in range(10):
            maskb=inds==b
            if maskb.any():
                ece += abs(yv[maskb].mean()-pv[maskb].mean()) * (maskb.sum()/total)
        cal=float(ece)
    except Exception:
        cal=float('nan')
    return {
        "n": int(len(yv)),
        "roc_auc": _safe_auc(yv, pv),
        "pr_auc": pr_auc,
        "brier": brier(yv, pv),
        "log_loss": log_loss(yv, pv),
        "calibration_error": cal,
        "precision": float(precision),
        "recall": float(recall),
    }


def regression_metrics(df: pd.DataFrame, pred_col="pred_value", y_col="actual_value") -> Dict[str, float]:
    if df.empty:
        return {"n":0,"mae":np.nan,"rmse":np.nan,"bias":np.nan,"directional_accuracy":np.nan}
    y=pd.to_numeric(df[y_col],errors='coerce'); p=pd.to_numeric(df[pred_col],errors='coerce')
    m=y.notna()&p.notna(); yv=y[m].to_numpy(float); pv=p[m].to_numpy(float)
    if len(yv)==0:
        return {"n":0,"mae":np.nan,"rmse":np.nan,"bias":np.nan,"directional_accuracy":np.nan}
    err=pv-yv
    da = float(np.mean(np.sign(pv)==np.sign(yv))) if np.any(yv!=0) else float('nan')
    return {"n":int(len(yv)),"mae":float(np.mean(np.abs(err))),"rmse":float(np.sqrt(np.mean(err**2))),"bias":float(np.mean(err)),"directional_accuracy":da}


def calibration_table(df: pd.DataFrame, prob_col="pred_proba", y_col="actual_value", bins: int = 10) -> pd.DataFrame:
    if df.empty: return pd.DataFrame()
    y=pd.to_numeric(df[y_col],errors='coerce'); p=pd.to_numeric(df[prob_col],errors='coerce')
    m=y.isin([0,1]) & p.notna(); d=pd.DataFrame({"y":y[m].astype(int),"p":p[m].astype(float)})
    if d.empty: return pd.DataFrame()
    d["bin"]=pd.cut(d["p"], bins=np.linspace(0,1,bins+1), include_lowest=True)
    g=d.groupby("bin", observed=True).agg(n=("y","size"),predicted=("p","mean"),actual=("y","mean")).reset_index()
    g["bin"]=g["bin"].astype(str)
    return g


def score_frame(joined: pd.DataFrame) -> pd.DataFrame:
    if joined is None or joined.empty: return pd.DataFrame()
    rows=[]
    for (task,horizon,model), g in joined.groupby(["task","horizon_label","model"], dropna=False):
        matured=g[g["actual_value"].notna()].copy() if "actual_value" in g.columns else g.iloc[0:0].copy()
        # infer kind
        kind="regression"
        if task in ("liquidity_depletion","liquidation_cascade","spread_expansion","large_trade_event"):
            kind="classification"
        elif task=="liquidity_regime":
            kind="multiclass"
        rec={"task":task,"horizon":horizon,"model":model,"kind":kind,"n_matured":int(len(matured))}
        if kind=="classification":
            rec.update(classification_metrics(matured))
        elif kind=="regression":
            rec.update(regression_metrics(matured))
        else:
            if not matured.empty and "actual_label" in matured.columns:
                rec["accuracy"]=float((matured["pred_label"].astype(str)==matured["actual_label"].astype(str)).mean())
            else:
                rec["accuracy"]=np.nan
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["task","horizon","n_matured","model"], ascending=[True,True,False,True])
