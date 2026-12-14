"""Causal HMM regime context for the regime-conditioned volatility model.

The one thing this module must get right is *what the HMM knew at each bar*.

Protocol
--------
1. The HMM is fitted on an early burn-in window.  Its parameters therefore use
   data that ends before the walk-forward evaluation starts.
2. For every later bar the **forward filter** is advanced with that bar's
   observation.  The resulting posterior at ``t`` uses only bars ``<= t``.  It is
   the filtered posterior, never the smoother.
3. If ``regime.refit_every_bars`` is set, a refit at origin ``F`` uses data
   through ``F`` and its probabilities are written **only for rows >= F**.
   Rows before ``F`` keep the probabilities produced by the previous model.  This
   makes every row's regime feature a function of observations at or before that
   row, even across refits.
4. The regime-HAR training sample starts after the burn-in, so no training row
   ever sees a state probability produced by a model fitted on its own future.

State labels are volatility ranks (``LOW_VOL`` ... ``HIGH_VOL``), not BULL/BEAR
claims: this project forecasts volatility, and naming a state "bullish" from a
Gaussian mean would be an unsupported directional statement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..config import Config
from ..features import compute_features
from ..hmm_model import RegimeModel, fit_gaussian_hmm
from ..scaling import FeatureScaler
from .config import VolatilitySettings
from .features import RegimeContext

LOGGER = logging.getLogger(__name__)

VOL_RANK_NAMES = ("LOW_VOL", "MID_LOW_VOL", "MID_HIGH_VOL", "HIGH_VOL", "EXTREME_VOL")


class _HMMSettings:
    """Minimal ``.get`` surface expected by :func:`fit_gaussian_hmm`."""

    def __init__(self, values: Dict[str, Any]) -> None:
        self._values = dict(values)

    def get(self, key: str, default: Any = None) -> Any:
        if key.startswith("hmm."):
            key = key.split(".", 1)[1]
        return self._values.get(key, default)


@dataclass
class RegimeFit:
    status: str
    message: str = ""
    fit_start: Optional[str] = None
    fit_end: Optional[str] = None
    n_train: int = 0
    n_components: int = 0
    log_likelihood: Optional[float] = None
    state_names: Optional[List[str]] = None
    warnings: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class CausalRegimeProvider:
    """Fits a Gaussian HMM on a burn-in window and filters it forward."""

    def __init__(self, cfg: Config, settings: VolatilitySettings) -> None:
        self.cfg = cfg
        self.settings = settings
        self.n_components = int(settings.regime.get("n_components", 4))
        self.burnin_bars = int(settings.regime.get("burnin_bars", 1500))
        self._features = None
        self._hmm_frame: Optional[pd.DataFrame] = None
        self._ready: Optional[np.ndarray] = None
        self._index: Optional[pd.DatetimeIndex] = None
        self._probs: Optional[pd.DataFrame] = None
        self._param_fit_index: Optional[np.ndarray] = None
        self._labels: Optional[pd.Series] = None
        self._ages: Optional[pd.Series] = None
        self.state_names: List[str] = []
        self.fit_history: List[RegimeFit] = []
        self._description = ""

    # -- preparation -----------------------------------------------------------
    def prepare(self, ohlcv: pd.DataFrame) -> None:
        """Run the project's causal feature pipeline once for the whole sample."""
        bundle = compute_features(ohlcv, self.cfg)
        self._features = bundle
        # compute_features trims its warm-up rows, so every alignment below uses the
        # timestamp index, never a positional offset into the raw frame.
        self._hmm_frame = bundle.frame.loc[:, bundle.hmm_columns].copy()
        self._ready = np.isfinite(self._hmm_frame.to_numpy(dtype="float64")).all(axis=1)
        self._index = ohlcv.index
        self._probs = pd.DataFrame(
            np.nan,
            index=self._index,
            columns=[f"state_{i}" for i in range(self.n_components)],
        )
        self._param_fit_index = np.full(len(self._index), -1, dtype="int64")
        self._labels = pd.Series(pd.NA, index=self._index, dtype="object")
        self._ages = pd.Series(np.nan, index=self._index, dtype="float64")

    @property
    def available(self) -> bool:
        return self._probs is not None and bool(np.isfinite(self._probs.to_numpy()).any())

    def fit_at(self, origin_idx: int) -> RegimeFit:
        """Fit on rows up to ``origin_idx`` and write filtered probabilities for rows >= it."""
        if self._hmm_frame is None or self._index is None:
            raise RuntimeError("CausalRegimeProvider.prepare() must be called first")
        origin_idx = int(max(0, min(int(origin_idx), len(self._index) - 1)))
        cutoff = self._index[origin_idx]
        train_all = self._hmm_frame.loc[self._hmm_frame.index <= cutoff]
        train = train_all.loc[np.isfinite(train_all.to_numpy(dtype="float64")).all(axis=1)]
        minimum = max(100, 10 * self.n_components)
        if len(train) < minimum:
            report = RegimeFit(
                status="failed",
                message=(
                    f"only {len(train)} finite HMM feature rows up to {cutoff}; "
                    f"need at least {minimum}"
                ),
                fit_end=str(cutoff),
            )
            self.fit_history.append(report)
            return report
        scaler = FeatureScaler(method="standard", winsorize_z=8.0, strict=True)
        scaler.fit(train, fit_start=str(train.index[0]), fit_end=str(train.index[-1]))
        hmm_cfg = _HMMSettings(
            {
                "covariance_type": str(self.settings.regime.get("covariance_type", "full")),
                "n_iter": int(self.settings.regime.get("n_iter", 150)),
                "n_init": int(self.settings.regime.get("n_init", 2)),
                "random_state": int(self.settings.evaluation.get("seed", 42)),
                "tol": 1e-4,
                "min_covar": 1e-3,
                "min_rows_per_parameter": 0,
                "strict_sample_guard": False,
            }
        )
        try:
            hmm, diagnostics = fit_gaussian_hmm(
                scaler.transform(train), self.n_components, cfg=hmm_cfg, verbose=False
            )
        except Exception as exc:  # noqa: BLE001 - surfaced in the fit report
            report = RegimeFit(
                status="failed",
                message=f"HMM fit failed: {type(exc).__name__}: {exc}",
                fit_end=str(cutoff),
                n_train=int(len(train)),
                n_components=self.n_components,
            )
            self.fit_history.append(report)
            return report

        model = RegimeModel(
            hmm=hmm,
            scaler=scaler,
            feature_names=list(self._hmm_frame.columns),
            config=self.cfg.as_dict() if hasattr(self.cfg, "as_dict") else {},
        )
        # Filtered posteriors over every usable row with the frozen parameters.  The
        # forward filter is prefix-stable, so the value at row t equals what a live
        # process running at t would have reported.
        usable = self._hmm_frame.loc[self._ready] if self._ready is not None else self._hmm_frame
        probs = model.filtered(usable)
        probs_df = pd.DataFrame(
            probs,
            index=usable.index,
            columns=[f"state_{i}" for i in range(self.n_components)],
        )
        keep = probs_df.index >= cutoff
        probs_df = probs_df.loc[keep]
        self._probs.loc[probs_df.index, probs_df.columns] = probs_df.to_numpy()
        self._param_fit_index[origin_idx:] = origin_idx

        # Name states by their training-sample volatility rank.
        train_probs = probs_df.reindex(train.index)
        train_states = np.argmax(train_probs.to_numpy(dtype="float64"), axis=1)
        train_var = (
            pd.to_numeric(self._features.frame["realized_vol_1h"], errors="coerce")
            if self._features is not None and "realized_vol_1h" in self._features.frame
            else pd.Series(np.nan, index=train.index)
        )
        train_var = train_var.reindex(train.index)
        means: Dict[int, float] = {}
        for state in range(self.n_components):
            mask = train_states == state
            if mask.any():
                value = train_var.iloc[np.flatnonzero(mask)].mean()
                means[state] = float(value) if np.isfinite(value) else np.inf
        order = sorted(range(self.n_components), key=lambda s: means.get(s, np.inf))
        names = [f"STATE_{s}" for s in range(self.n_components)]
        for rank, state in enumerate(order):
            names[state] = (
                VOL_RANK_NAMES[rank]
                if rank < len(VOL_RANK_NAMES)
                else f"VOL_RANK_{rank + 1}"
            )
        self.state_names = names
        self._rebuild_labels_and_ages()
        self._description = (
            f"Gaussian HMM, {self.n_components} states, "
            f"{str(self.settings.regime.get('covariance_type', 'full'))} covariance, "
            f"fitted on {train.index[0]} .. {train.index[-1]}; filtered posteriors only"
        )
        report = RegimeFit(
            status="ok",
            fit_start=str(train.index[0]),
            fit_end=str(train.index[-1]),
            n_train=int(len(train)),
            n_components=self.n_components,
            log_likelihood=float(diagnostics.get("log_likelihood", np.nan)),
            state_names=list(self.state_names),
            warnings=list(diagnostics.get("convergence_warnings", [])),
        )
        self.fit_history.append(report)
        return report

    def _rebuild_labels_and_ages(self) -> None:
        if self._probs is None:
            return
        values = self._probs.to_numpy(dtype="float64")
        valid = np.isfinite(values).all(axis=1)
        states = np.full(len(values), -1, dtype="int64")
        if valid.any():
            states[valid] = np.argmax(values[valid], axis=1)
        labels = pd.Series(pd.NA, index=self._probs.index, dtype="object")
        for state, name in enumerate(self.state_names):
            labels.loc[states == state] = name
        self._labels = labels
        ages = np.full(len(values), np.nan, dtype="float64")
        run = 0
        previous = None
        for i, state in enumerate(states):
            if state < 0:
                ages[i] = np.nan
                continue
            run = run + 1 if state == previous else 1
            ages[i] = float(run)
            previous = state
        self._ages = pd.Series(ages, index=self._probs.index, dtype="float64")

    # -- read ------------------------------------------------------------------
    def context(self) -> Optional[RegimeContext]:
        if self._probs is None or self._labels is None or self._ages is None:
            return None
        if not bool(np.isfinite(self._probs.to_numpy(dtype="float64")).any()):
            return None
        # Copies: a later refit must not mutate a context already handed to a model.
        return RegimeContext(
            probabilities=self._probs.copy(),
            labels=self._labels.copy(),
            ages=self._ages.copy(),
            state_names=list(self.state_names),
            fit_start=self.fit_history[-1].fit_start if self.fit_history else None,
            fit_end=self.fit_history[-1].fit_end if self.fit_history else None,
            model_description=self._description,
            filtered_is_prefix_stable=True,
        )

    def first_usable_index(self) -> int:
        """First row whose regime probability comes from a model fitted at or before it."""
        if self._param_fit_index is None or self._probs is None:
            return 0
        valid = np.flatnonzero(
            (self._param_fit_index >= 0)
            & np.isfinite(self._probs.to_numpy(dtype="float64")).all(axis=1)
        )
        return int(valid[0]) if valid.size else len(self._param_fit_index)
