from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional, Sequence
import numpy as np

STATES = ('BULL','BEAR','SIDEWAYS','LOW_VOL')
HORIZONS = [1,4,8,12,24,48,96]
def clamp_prob(p: np.ndarray | float, eps: float = 1e-12) -> np.ndarray | float:
    if isinstance(p, (float,int,np.floating,np.integer)):
        v = float(p)
        if v < eps: v = eps
        if v > 1-eps: v = 1-eps
        return v
    arr = np.asarray(p, dtype=float)
    arr = np.clip(arr, eps, 1-eps)
    return arr

def isfinite_array(x: np.ndarray) -> bool:
    return bool(np.isfinite(x).all())

def compute_regime_age(regimes: Sequence[str], current_idx: int, min_age: int = 0) -> int:
    if current_idx < 0 or current_idx >= len(regimes): return 0
    rcur = regimes[current_idx]
    age = 0
    j = current_idx
    while j >= 0 and regimes[j] == rcur:
        age += 1; j -= 1
    return age

def survival_probability(emp_surv: Dict[str, np.ndarray], state: str, age: int, k: int, max_d: int) -> float:
    if state not in emp_surv: return 0.5
    surv = emp_surv[state]
    a = max(0,int(age)); kk = max(0,int(k))
    if a >= len(surv): return 0.0
    s_a = surv[a] if a < len(surv) else 0.0
    s_ak = surv[a+kk] if (a+kk) < len(surv) else 0.0
    if s_a <= 0.0: return 0.0
    return float(np.clip(s_ak/s_a, 0.0, 1.0))

def expected_remaining_duration(emp_surv: Dict[str, np.ndarray], state: str, age: int, max_d: int) -> float:
    if state not in emp_surv: return float(max_d/2)
    surv = emp_surv[state]
    a = max(0,int(age))
    rem = 0.0
    m = min(max_d, len(surv)-a)
    for k in range(1,m):
        s_a = surv[a]; s_ak = surv[a+k]
        p = (s_ak/s_a) if s_a>0 else 0
        rem += p
    return float(rem)
