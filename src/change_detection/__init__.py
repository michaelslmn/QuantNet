"""Online change-point detection, sitting alongside the HMM rather than replacing it.

The HMM answers *"what regime are we in?"* These detectors answer a different and much
narrower question: *"has the statistical behaviour of this series just changed?"*

They are deliberately separate modules because they make different mistakes. The HMM
smooths, so it is slow to notice an abrupt shift and slow to forget one. CUSUM notices a
sustained shift in the mean but is blind to a pure variance shift unless you standardize.
BOCPD maintains an explicit posterior over *when* the last change happened, which is the
only one of the three that can say "the run is unusually long" as a calibrated number.

Shared guarantees, enforced by tests in ``tests/test_change_detection.py``:

* **Causal.** The reading at bar ``t`` uses bars through ``t`` and nothing after. There
  are no centred windows anywhere in this package.
* **No repainting.** Running over a truncated history produces exactly the same values at
  the shared timestamps as running over the full history. That is asserted directly rather
  than argued from the code.
* **Never raw price.** Both detectors expect a stationary input (a return, a volatility,
  or a standardized return). A level series like BTC's price is non-stationary and would
  trip a mean-shift test on the first bar of any window, so the input preparation in
  :mod:`src.change_detection.features` exists to make that impossible by default.
"""

from __future__ import annotations

from src.change_detection.bocpd import (
    BOCPDDetector,
    BOCPDParams,
    GaussianPredictive,
    NormalInverseGamma,
    change_probability,
    fit_prior_from_prefix,
)
from src.change_detection.cusum import CUSUMDetector, CUSUMParams, CUSUMMode
from src.change_detection.engine import (
    HMM_REGIMES,
    HIGH_VOL_NOTE,
    ChangeDetectionEngine,
    ChangeStatus,
    EngineParams,
)
from src.change_detection.features import (
    INPUT_NAMES,
    DetectorInputs,
    prepare_inputs,
)
from src.change_detection.pelt import (
    DEFAULT_MATCHING_WINDOW_BARS,
    PELTCausalResult,
    PELTDetector,
    PELTParams,
    PELTSegmentation,
    STATUS_CONFIRMED,
    STATUS_HISTORICAL,
    STATUS_PROVISIONAL,
    available_cost_models,
    compare_with_cusum_bocpd,
    match_one_to_one,
)

__all__ = [
    "BOCPDDetector",
    "BOCPDParams",
    "CUSUMDetector",
    "CUSUMParams",
    "CUSUMMode",
    "ChangeDetectionEngine",
    "ChangeStatus",
    "DEFAULT_MATCHING_WINDOW_BARS",
    "DetectorInputs",
    "EngineParams",
    "GaussianPredictive",
    "HMM_REGIMES",
    "HIGH_VOL_NOTE",
    "INPUT_NAMES",
    "NormalInverseGamma",
    "PELTCausalResult",
    "PELTDetector",
    "PELTParams",
    "PELTSegmentation",
    "STATUS_CONFIRMED",
    "STATUS_HISTORICAL",
    "STATUS_PROVISIONAL",
    "available_cost_models",
    "change_probability",
    "compare_with_cusum_bocpd",
    "fit_prior_from_prefix",
    "match_one_to_one",
    "prepare_inputs",
]