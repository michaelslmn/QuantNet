from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
from pathlib import Path
import numpy as np

from .base import BaseHSMM, extract_regime_segments
from .hsmm import HSMM, HSMMConfig
from .utils import STATES, HORIZONS, clamp_prob, compute_regime_age, survival_probability, expected_remaining_duration
@dataclass
class NHSMMConfig:
    max_duration_bars: int = 288
    min_duration_bars: int = 1
    states: Tuple[str,...] = STATES
    covariates: Tuple[str,...] = ('regime_age','standardized_return','realized_vol','momentum','trend_strength','hmm_confidence','cusum_score','bocpd_probability')
    hazard_model: str = 'cloglog'
    transition_model: str = 'multinomial_logit'
    l2: float = 1.0
    max_iter: int = 50

def _design_age(age: np.ndarray, use_log: bool = True) -> np.ndarray:
    a = np.asarray(age, dtype=float)
    cols = [np.ones_like(a)]
    if use_log:
        cols.append(np.log1p(a))
    else:
        cols.append(a)
        cols.append(a * a / (288.0 ** 2))
    return np.column_stack(cols)

def _cloglog_link(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50, 50)
    return 1.0 - np.exp(-np.exp(z))

def _logit_link(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))

@dataclass
class NonHomogeneousHSMM(BaseHSMM):
    config: NHSMMConfig = field(default_factory=NHSMMConfig)
    hazard_coefs: Dict[str, np.ndarray] = field(default_factory=dict)
    trans_coefs: Dict[str, np.ndarray] = field(default_factory=dict)
    base_hsmm: HSMM = field(default_factory=HSMM)
    fitted: bool = False

    def fit(self, regimes, features=None, hsmm: HSMM | None = None, **kwargs) -> 'NonHomogeneousHSMM':
        regimes = list(regimes)
        self.base_hsmm = hsmm or HSMM().fit(regimes)
        if features is None:
            features = {}
        for name, arr in features.items():
            a = np.asarray(arr, dtype=float)
            if a.ndim == 1 and a.size and not np.isfinite(a).all():
                raise ValueError(f'non-finite values in feature {name!r}: {int((~np.isfinite(a)).sum())} of {a.size}')
        X_list, y_list, age_list, regime_idx = [], [], [], []
        for t in range(1, len(regimes)):
            if regimes[t] == regimes[t-1]:
                age = compute_regime_age(regimes, t)
                if age < self.config.min_duration_bars:
                    continue
                X_list.append(self._features_at(features, t, age))
                y_list.append(0)
                age_list.append(age)
                regime_idx.append(regimes[t])
            else:
                age = compute_regime_age(regimes, t-1)
                if age < self.config.min_duration_bars:
                    continue
                X_list.append(self._features_at(features, t-1, age))
                y_list.append(1)
                age_list.append(age)
                regime_idx.append(regimes[t])
        if not X_list:
            self.fitted = False
            return self
        X = np.vstack(X_list)
        y = np.array(y_list, dtype=float)
        ages = np.array(age_list, dtype=float)
        X_design = self._hazard_design(X, ages)
        for s in self.config.states:
            mask = np.array([r == s for r in regime_idx], dtype=bool)
            if mask.sum() < 2: continue
            beta = self._fit_logistic(X_design[mask], y[mask])
            self.hazard_coefs[s] = beta
        self._fit_transitions(regimes, features, regime_idx, y)
        self.fitted = True
        return self

    def _features_at(self, features: Dict[str, np.ndarray], t: int, age: float) -> np.ndarray:
        vals = [age]
        for c in self.config.covariates:
            if c == 'regime_age':
                continue
            arr = features.get(c)
            if arr is None:
                vals.append(0.0)
            else:
                arr = np.asarray(arr, dtype=float)
                vals.append(float(arr[t]) if t < len(arr) else 0.0)
        return np.array(vals, dtype=float)

    def _hazard_design(self, X: np.ndarray, ages: np.ndarray) -> np.ndarray:
        age_col = X[:, 0].reshape(-1, 1)
        rest = X[:, 1:]
        age_design = _design_age(age_col)
        return np.hstack([age_design, rest])

    def _fit_logistic(self, X: np.ndarray, y: np.ndarray, max_iter: int = 50) -> np.ndarray:
        n, d = X.shape
        beta = np.zeros(d)
        L = np.eye(d) * self.config.l2; L[0,0] = 0.0
        for _ in range(max_iter):
            z = np.clip(X @ beta, -50, 50)
            p = _logit_link(z)
            W = np.clip(p*(1-p), 1e-8, 1.0)
            grad = X.T @ (y - p) - L @ beta
            H = -X.T @ (X * W[:, None]) - L
            try:
                step = np.linalg.solve(H, -grad)
            except np.linalg.LinAlgError:
                break
            beta = beta + step
            if np.linalg.norm(step) < 1e-6: break
        return beta

    def _fit_transitions(self, regimes, features, regime_idx, end_flags):
        counts = {}
        for t in range(1, len(regimes)):
            if regimes[t] != regimes[t-1]:
                i = regimes[t-1]; j = regimes[t]
                counts.setdefault(i, {}).setdefault(j, 0)
                counts[i][j] += 1
        for i in self.config.states:
            row = counts.get(i, {})
            s = sum(row.values()) or 1
            probs = np.array([row.get(j, 0) for j in self.config.states]) / s
            self.trans_coefs[i] = probs

    def predict_persistence(self, regimes, idx=None, horizons=None, features=None) -> Dict[str, Any]:
        if features is None: features = {}
        regimes = list(regimes)
        if idx is None: idx = len(regimes)-1
        horizons = list(horizons) if horizons else HORIZONS
        age = compute_regime_age(regimes, idx)
        state = regimes[idx] if idx < len(regimes) else 'SIDEWAYS'
        base = self.base_hsmm.predict_persistence(regimes, idx=idx, horizons=horizons, features=features)
        if not self.fitted or state not in self.hazard_coefs:
            return base
        X = self._features_at(features, idx, age)
        X_design = self._hazard_design(X.reshape(1,-1), np.array([age]))
        beta = self.hazard_coefs[state]
        z = float(np.asarray(X_design @ beta).ravel()[0])
        h = _cloglog_link(np.array([z]))[0]
        out = dict(base)
        for k in horizons:
            surv = float((1.0 - h) ** k)
            surv = float(np.clip(surv, 0.0, 1.0))
            out[f'nhsmm_survival_{k}'] = surv
            if k in HSMM.END_BEFORE:
                out[f'nhsmm_end_before_{HSMM.END_BEFORE[k]}'] = float(1.0 - surv)
        out['nhsmm_expected_remaining_bars'] = float(1.0/h) if h>1e-6 else float(self.config.max_duration_bars)
        if h > 1e-9 and h < 1.0:
            med = float(np.floor(np.log(0.5) / np.log(1.0 - h)) + 1.0)
        else:
            med = float(self.config.max_duration_bars)
        out['nhsmm_median_remaining_bars'] = float(min(med, float(self.config.max_duration_bars)))
        return out

    def predict_current(self, regimes, idx=None, features=None) -> Dict[str, Any]:
        out = self.predict_persistence(regimes, idx=idx, horizons=(1,), features=features)
        return {
            'current_regime': out.get('current_regime'),
            'current_regime_age_bars': out.get('current_regime_age_bars', 0),
        }

    def predict_remaining_duration(self, regimes, idx=None, features=None) -> Dict[str, Any]:
        out = self.predict_persistence(regimes, idx=idx, horizons=(1,), features=features)
        if 'nhsmm_expected_remaining_bars' in out:
            return {
                'nhsmm_expected_remaining_bars': out['nhsmm_expected_remaining_bars'],
                'nhsmm_median_remaining_bars': out.get(
                    'nhsmm_median_remaining_bars', out['nhsmm_expected_remaining_bars']
                ),
            }
        return self.base_hsmm.predict_remaining_duration(regimes, idx=idx, features=features)

    def predict_next_regime(self, regimes, idx=None, features=None) -> Dict[str, Any]:
        regimes = list(regimes)
        if idx is None: idx = len(regimes)-1
        state = regimes[idx] if idx < len(regimes) else 'SIDEWAYS'
        probs = self.trans_coefs.get(state)
        if probs is None: return self.base_hsmm.predict_next_regime(regimes, idx)
        out = {}
        for j, st in enumerate(self.config.states):
            out[f'nhsmm_next_{st.lower()}_prob'] = float(clamp_prob(probs[j]))
        return out

    def _to_dict(self) -> Dict[str, Any]:
        return {
            'config': asdict(self.config),
            'hazard_coefs': {k: v.tolist() for k, v in self.hazard_coefs.items()},
            'trans_coefs': {k: v.tolist() for k, v in self.trans_coefs.items()},
            'fitted': self.fitted,
            'base_hsmm': self.base_hsmm._to_dict(),
        }

    def _from_dict(self, d: Dict[str, Any]) -> None:
        self.config = NHSMMConfig(**d['config'])
        self.hazard_coefs = {k: np.array(v) for k, v in d.get('hazard_coefs', {}).items()}
        self.trans_coefs = {k: np.array(v) for k, v in d.get('trans_coefs', {}).items()}
        self.fitted = d.get('fitted', False)
        self.base_hsmm = HSMM(); self.base_hsmm._from_dict(d.get('base_hsmm', {}))
