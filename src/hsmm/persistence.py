from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from .utils import STATES, HORIZONS, clamp_prob
from .base import extract_regime_segments
def compute_persistence_targets(regimes: Sequence[str], horizons: Optional[Sequence[int]] = None) -> pd.DataFrame:
    horizons = list(horizons) if horizons else HORIZONS
    n = len(regimes)
    data = {'t': np.arange(n)}
    arr = list(regimes)
    for k in horizons:
        col = np.full(n, np.nan)
        for t in range(0, n - k):
            col[t] = 1.0 if arr[t + k] == arr[t] else 0.0
        data[f'y_{k}'] = col
    return pd.DataFrame(data)

def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else 0.0

def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.mean((p - y) ** 2))

def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float); p = np.asarray(p, float)
    if len(np.unique(y)) < 2:
        return float('nan')
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1; n_pos = int(pos.sum()); n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    rank_sum_pos = ranks[pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(y, float); p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() / len(p) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)

def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y, float); p = np.asarray(p, float)
    pred = (p >= threshold).astype(float)
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    acc = _safe_div(tp + tn, tp + tn + fp + fn)
    recall = _safe_div(tp, tp + fn)
    precision = _safe_div(tp, tp + fp)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    specificity = _safe_div(tn, tn + fp)
    balanced = (recall + specificity) / 2 if (tp + fn) > 0 and (tn + fp) > 0 else float('nan')
    return {'accuracy': acc, 'balanced_accuracy': float(balanced), 'precision': precision,
            'recall': recall, 'f1': f1, 'specificity': specificity}

def evaluate_persistence(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"y and p shape mismatch: {y.shape} vs {p.shape}")
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() == 0:
        return {}
    y = np.asarray(y, float)[m]; p = np.asarray(p, float)[m]
    out = {
        'brier': brier_score(y, p),
        'log_loss': log_loss(y, p),
        'roc_auc': roc_auc(y, p),
        'ece': expected_calibration_error(y, p),
        'base_rate': float(y.mean()),
        'n': int(len(y)),
    }
    out.update(classification_metrics(y, p))
    return out
@dataclass
class WalkForwardConfig:
    train_window_bars: int = 100000
    test_stride: int = 24
    retrain_frequency: int = 96

@dataclass
class PersistenceEvaluator:
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    horizons: Tuple[int, ...] = tuple(HORIZONS)

    def evaluate(self, regimes, features=None, model_factory=None, target_regimes=None) -> Dict[str, Any]:
        regimes = list(regimes)
        if target_regimes is None:
            target_regimes = regimes
        if features is None:
            features = {}
        n = len(regimes)
        cfg = self.walk_forward
        train_window = cfg.train_window_bars
        if n <= train_window:
            train_window = max(1, n // 2)
        preds = {k: np.full(n, np.nan) for k in self.horizons}
        preds_state = np.full(n, np.nan, dtype=object)
        test_pos = np.zeros(n, dtype=bool)
        start = train_window
        last_fit = -10**9
        model = None
        t = start
        while t < n:
            if model is None or (t - last_fit) >= cfg.retrain_frequency:
                lo = max(0, t - train_window)
                train_feats = {k: np.asarray(v)[lo:t] for k, v in features.items()}
                model = model_factory(regimes[lo:t], train_feats)
                last_fit = t
            if model is not None:
                out = model.predict_persistence(regimes[:t], idx=t - 1, horizons=self.horizons, features=features)
                i = t - 1
                for k in self.horizons:
                    key = None
                    for cand in (f'nhsmm_survival_{k}', f'hsmm_survival_{k}'):
                        if cand in out:
                            key = cand; break
                    if key is not None:
                        preds[k][i] = float(out[key])
                preds_state[i] = out.get('current_regime', regimes[i])
                test_pos[i] = True
            t += cfg.test_stride
        targets = compute_persistence_targets(target_regimes, self.horizons)
        metrics: Dict[str, Dict[str, float]] = {}
        for k in self.horizons:
            col = f'y_{k}'
            m = test_pos & ~np.isnan(preds[k]) & ~targets[col].isna().to_numpy()
            if m.sum() == 0:
                metrics[str(k)] = {}
                continue
            metrics[str(k)] = evaluate_persistence(targets[col].to_numpy()[m], preds[k][m])
        predictions = pd.DataFrame({
            't': np.arange(n),
            'regime': regimes,
            'target_regime': list(target_regimes),
            'is_test': test_pos,
        })
        for k in self.horizons:
            predictions[f'persistence_{k}'] = preds[k]
        return {'metrics': metrics, 'predictions': predictions}
