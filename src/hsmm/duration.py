from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Sequence, Optional, Tuple
import numpy as np
from scipy.stats import nbinom, poisson

from .base import extract_regime_segments
from .utils import STATES
class DurationDistribution:
    def pmf(self, d: int) -> float: raise NotImplementedError
    def survival(self, d: int) -> float: raise NotImplementedError
    def expected(self) -> float: raise NotImplementedError
    def to_dict(self) -> Dict[str, Any]: return {'type': self.__class__.__name__}
    @classmethod
    def from_dict(cls, d: Dict[str, Any]): raise NotImplementedError

class EmpiricalDuration(DurationDistribution):
    def __init__(self, counts: np.ndarray, max_d: int):
        self.counts = counts.astype(float); self.max_d = max_d
        s = self.counts.sum()
        self.probs = self.counts/s if s>0 else self.counts
    def pmf(self, d: int) -> float:
        if d < 0 or d >= len(self.probs): return 0.0
        return float(self.probs[d])
    def survival(self, d: int) -> float:
        if d < 0: return 1.0
        if d >= len(self.probs): return 0.0
        return float(self.probs[d+1:].sum()) if (d+1 < len(self.probs)) else 0.0
    def expected(self) -> float:
        x = np.arange(len(self.probs)); return float((x*self.probs).sum())
    def to_dict(self) -> Dict[str, Any]:
        return {'type':'EmpiricalDuration','probs': self.probs.tolist(),'max_d':self.max_d}
    @classmethod
    def from_dict(cls, d: Dict[str, Any]):
        return cls(np.array(d['probs']), int(d['max_d']))

class PoissonDuration(DurationDistribution):
    """Shifted Poisson: support {1, 2, ...}, D = 1 + Poisson(mu)."""
    def __init__(self, mu: float, max_d: int):
        self.mu = mu; self.max_d = max_d
    def pmf(self, d: int) -> float:
        if d < 1: return 0.0
        return float(poisson.pmf(d - 1, mu=self.mu))
    def survival(self, d: int) -> float:
        if d < 0: return 1.0
        return float(poisson.sf(d - 1, mu=self.mu))
    def expected(self) -> float: return float(1.0 + self.mu)
    def to_dict(self) -> Dict[str, Any]:
        return {'type':'PoissonDuration','mu': self.mu,'max_d':self.max_d}
    @classmethod
    def from_dict(cls, d: Dict[str, Any]):
        return cls(float(d['mu']), int(d['max_d']))

class NegativeBinomialDuration(DurationDistribution):
    """Shifted negative binomial: support {1, 2, ...}, D = 1 + NB(n, p).

    scipy's nbinom lives on {0, 1, ...}; durations are >= 1, so the pmf/survival
    are evaluated at d-1. This guarantees pmf(0) == 0 (an impossible duration).
    """
    def __init__(self, n: float, p: float, max_d: int):
        self.n = n; self.p = p; self.max_d = max_d
    def pmf(self, d: int) -> float:
        if d < 1: return 0.0
        return float(nbinom.pmf(d - 1, n=self.n, p=self.p))
    def survival(self, d: int) -> float:
        if d < 0: return 1.0
        return float(nbinom.sf(d - 1, n=self.n, p=self.p))
    def expected(self) -> float: return float(1.0 + nbinom.mean(self.n, self.p))
    def to_dict(self) -> Dict[str, Any]:
        return {'type':'NegativeBinomialDuration','n':self.n,'p':self.p,'max_d':self.max_d}
    @classmethod
    def from_dict(cls, d: Dict[str, Any]):
        return cls(float(d['n']), float(d['p']), int(d['max_d']))
def fit_duration_distribution(durations: Sequence[int], dist: str = 'negative_binomial', max_d: int = 288) -> DurationDistribution:
    dlist = np.array([int(x) for x in durations if x>=1])
    if len(dlist)==0: dlist = np.array([1])
    if dist == 'empirical':
        counts = np.zeros(max_d+1, dtype=float)
        for x in dlist: counts[min(int(x),max_d)] += 1.0
        return EmpiricalDuration(counts, max_d)
    if dist == 'poisson':
        mu = float(dlist.mean()) - 1.0 if len(dlist)>0 else 1.0
        if mu < 0.1: mu = 0.1
        return PoissonDuration(mu, max_d)
    if dist == 'negative_binomial':
        x = dlist
        if len(x) < 2:
            ms = float(x.mean()) - 1.0
            return PoissonDuration(max(ms, 0.1), max_d)
        m = float(x.mean()); v = float(x.var()) if x.var()>=1e-12 else m
        ms = m - 1.0  # shifted mean of D' = D - 1 (variance is shift-invariant)
        if v <= max(ms, 1e-12): return PoissonDuration(max(ms, 0.1), max_d)
        p = ms/v if v>0 else 0.5
        n = ms*p/(1-p) if (1-p)>0 else 1.0
        if n < 1e-3: n = 1e-3; p = ms/(ms+n)
        return NegativeBinomialDuration(n,p,max_d)
    return EmpiricalDuration(_counts_emp(dlist,max_d), max_d)

def _counts_emp(dlist, max_d):
    counts = np.zeros(max_d+1,float)
    for x in dlist: counts[min(int(x),max_d)] += 1.0
    return counts
