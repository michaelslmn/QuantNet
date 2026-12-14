from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

STATES = ('BULL','BEAR','SIDEWAYS','LOW_VOL')
HORIZONS = [1,4,8,12,24,48,96]

@dataclass
class RegimeSegment:
    state: str
    length: int
    start_idx: int
    end_idx: int

def extract_regime_segments(regimes: Sequence[str], states: Sequence[str] | None = None) -> List[RegimeSegment]:
    if states is None:
        states = list(STATES)
    segs: List[RegimeSegment] = []
    if not regimes:
        return segs
    cur = regimes[0]; start = 0
    for i,r in enumerate(regimes[1:], start=1):
        if r != cur:
            segs.append(RegimeSegment(state=cur, length=i-start, start_idx=start, end_idx=i-1))
            cur = r; start = i
    segs.append(RegimeSegment(state=cur, length=len(regimes)-start, start_idx=start, end_idx=len(regimes)-1))
    return segs
class BaseHSMM:
    def fit(self, *args, **kwargs):
        raise NotImplementedError
    def predict_current(self, *args, **kwargs):
        raise NotImplementedError
    def predict_persistence(self, *args, **kwargs):
        raise NotImplementedError
    def predict_remaining_duration(self, *args, **kwargs):
        raise NotImplementedError
    def predict_next_regime(self, *args, **kwargs):
        raise NotImplementedError
    def save(self, path: str | Path) -> None:
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self._to_dict(), indent=2), encoding='utf-8')
    def load(self, path: str | Path) -> None:
        p = Path(path)
        self._from_dict(json.loads(p.read_text(encoding='utf-8')))
    def _to_dict(self) -> Dict[str, Any]:
        return {}
    def _from_dict(self, d: Dict[str, Any]) -> None:
        pass
