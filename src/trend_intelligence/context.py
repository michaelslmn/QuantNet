"""Shared container for causal HMM regime context.

Kept in its own module so the feature builder can accept a regime context without
importing the fitting code (which pulls in hmmlearn) and without a circular
import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class TrendRegimeContext:
    """Filtered (forward-only) HMM posteriors aligned to the candle index.

    ``probabilities`` are **filtered** posteriors: the probability of each state at
    row ``t`` given observations up to ``t``.  The smoother is never used.
    """

    probabilities: pd.DataFrame
    labels: pd.Series
    ages: pd.Series
    entropy: pd.Series
    state_names: List[str]
    prob_transition: Optional[pd.Series] = None
    fit_start: Optional[str] = None
    fit_end: Optional[str] = None
    model_description: str = ""
    filtered_is_prefix_stable: bool = True
    warnings: List[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.probabilities is None or self.probabilities.empty

    def row(self, index: int) -> Dict[str, Any]:
        probs = self.probabilities.iloc[int(index)].to_numpy(dtype="float64")
        safe = np.clip(probs, 1e-12, 1.0)
        transition = (
            float(self.prob_transition.iloc[int(index)])
            if self.prob_transition is not None
            else float("nan")
        )
        return {
            "hmm_regime": str(self.labels.iloc[int(index)]),
            "hmm_regime_age": float(self.ages.iloc[int(index)]),
            "hmm_regime_entropy": float(-np.sum(safe * np.log(safe))),
            "hmm_prob_transition": transition,
            "hmm_probabilities": {
                str(name): float(value)
                for name, value in zip(self.probabilities.columns, probs)
            },
        }
