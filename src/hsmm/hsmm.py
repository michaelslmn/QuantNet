from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import asdict

from .base import BaseHSMM, RegimeSegment, extract_regime_segments
from .duration import (
    DurationDistribution,
    EmpiricalDuration,
    NegativeBinomialDuration,
    PoissonDuration,
    fit_duration_distribution,
)
from .utils import STATES, HORIZONS, clamp_prob, compute_regime_age, survival_probability, expected_remaining_duration, isfinite_array
@dataclass
class HSMMConfig:
    duration_distribution: str = 'negative_binomial'
    max_duration_bars: int = 288
    min_duration_bars: int = 1
    states: Tuple[str,...] = ('BULL','BEAR','SIDEWAYS','LOW_VOL')

@dataclass
class HSMM(BaseHSMM):
    config: HSMMConfig = field(default_factory=HSMMConfig)
    duration_models: Dict[str, DurationDistribution] = field(default_factory=dict)
    empirical_surv: Dict[str, np.ndarray] = field(default_factory=dict)

    def fit(self, regimes: Sequence[str], **kwargs) -> 'HSMM':
        regimes = list(regimes)
        segs = extract_regime_segments(regimes, self.config.states)
        for s in self.config.states:
            durs = [sg.length for sg in segs if sg.state == s]
            dm = fit_duration_distribution(durs, self.config.duration_distribution, self.config.max_duration_bars)
            self.duration_models[s] = dm
            surv = np.zeros(self.config.max_duration_bars + 1, dtype=float)
            for d in range(0, self.config.max_duration_bars + 1):
                surv[d] = dm.survival(d)
            self.empirical_surv[s] = surv
        return self

    def predict_current(self, regimes: Sequence[str], idx: int | None = None, features=None) -> Dict[str, Any]:
        regimes = list(regimes)
        if idx is None: idx = len(regimes)-1
        age = compute_regime_age(regimes, idx)
        state = regimes[idx] if idx < len(regimes) else 'SIDEWAYS'
        return {'current_regime': state, 'current_regime_age_bars': age}

    END_BEFORE = {4: '1h', 12: '3h', 24: '6h', 48: '12h', 96: '24h'}

    def predict_persistence(self, regimes: Sequence[str], idx: int | None = None, horizons: Optional[Sequence[int]] = None, features=None) -> Dict[str, Any]:
        regimes = list(regimes)
        if idx is None: idx = len(regimes)-1
        horizons = list(horizons) if horizons else HORIZONS
        age = compute_regime_age(regimes, idx)
        state = regimes[idx] if idx < len(regimes) else 'SIDEWAYS'
        out = {'current_regime': state, 'current_regime_age_bars': age}
        for k in horizons:
            p = survival_probability(self.empirical_surv, state, age, k, self.config.max_duration_bars)
            out[f'hsmm_survival_{k}'] = float(p)
            if k in self.END_BEFORE:
                out[f'hsmm_end_before_{self.END_BEFORE[k]}'] = float(1.0 - p)
        return out

    def predict_remaining_duration(self, regimes: Sequence[str], idx: int | None = None, features=None) -> Dict[str, Any]:
        regimes = list(regimes)
        if idx is None: idx = len(regimes)-1
        age = compute_regime_age(regimes, idx)
        state = regimes[idx] if idx < len(regimes) else 'SIDEWAYS'
        rem = expected_remaining_duration(self.empirical_surv, state, age, self.config.max_duration_bars)
        surv = self.empirical_surv.get(state)
        median = float(self.config.max_duration_bars)
        if surv is not None and age < len(surv):
            s_a = surv[age]
            if s_a > 0:
                for d in range(age, self.config.max_duration_bars):
                    s_next = surv[d + 1] if (d + 1) < len(surv) else 0.0
                    if s_next / s_a <= 0.5:
                        median = float(d - age + 1)
                        break
        return {'hsmm_expected_remaining_bars': float(rem), 'hsmm_median_remaining_bars': median}

    def predict_next_regime(self, regimes: Sequence[str], idx: int | None = None, features=None) -> Dict[str, Any]:
        segs = extract_regime_segments(list(regimes), self.config.states)
        if len(segs) < 2: return {f'hsmm_next_{s.lower()}_prob': 0.0 for s in self.config.states}
        trans = {s: 0.0 for s in self.config.states}
        for t in range(len(segs)-1):
            ns = segs[t+1].state
            if ns in trans: trans[ns] += 1.0
        s = sum(trans.values()) or 1.0
        out = {}
        for st in self.config.states:
            out[f'hsmm_next_{st.lower()}_prob'] = float(clamp_prob(trans.get(st,0.0)/s))
        return out

    def _to_dict(self) -> Dict[str, Any]:
        d = {'config': asdict(self.config), 'duration_models': {}, 'empirical_surv': {}}
        for k,v in self.duration_models.items():
            d['duration_models'][k] = v.to_dict()
        for k,v in self.empirical_surv.items():
            d['empirical_surv'][k] = v.tolist()
        return d

    def _from_dict(self, d: Dict[str, Any]) -> None:
        self.config = HSMMConfig(**d['config'])
        self.duration_models = {}
        for k,v in d.get('duration_models',{}).items():
            t = v['type']
            if t == 'EmpiricalDuration': self.duration_models[k] = EmpiricalDuration.from_dict(v)
            elif t == 'PoissonDuration': self.duration_models[k] = PoissonDuration.from_dict(v)
            elif t == 'NegativeBinomialDuration': self.duration_models[k] = NegativeBinomialDuration.from_dict(v)
        self.empirical_surv = {k:np.array(v) for k,v in d.get('empirical_surv',{}).items()}
