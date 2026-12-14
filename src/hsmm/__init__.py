from __future__ import annotations
from .base import BaseHSMM, RegimeSegment, extract_regime_segments
from .duration import (
    DurationDistribution,
    EmpiricalDuration,
    NegativeBinomialDuration,
    PoissonDuration,
    fit_duration_distribution,
)
from .hsmm import HSMM, HSMMConfig
from .nhsmm import NonHomogeneousHSMM, NHSMMConfig
from .persistence import (
    PersistenceEvaluator,
    WalkForwardConfig,
    compute_persistence_targets,
    evaluate_persistence,
)
from .utils import (
    compute_regime_age,
    survival_probability,
    expected_remaining_duration,
    clamp_prob,
    isfinite_array,
)

__all__ = [
    'BaseHSMM','RegimeSegment','extract_regime_segments',
    'DurationDistribution','EmpiricalDuration','NegativeBinomialDuration','PoissonDuration','fit_duration_distribution',
    'HSMM','HSMMConfig','NonHomogeneousHSMM','NHSMMConfig',
    'PersistenceEvaluator','WalkForwardConfig','compute_persistence_targets','evaluate_persistence',
    'compute_regime_age','survival_probability','expected_remaining_duration','clamp_prob','isfinite_array',
]
