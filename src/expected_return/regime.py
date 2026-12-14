"""Causal HMM regime context for expected-return models.

The provider reuses the project's existing HMM stack
(:func:`src.features.compute_features`, :class:`src.scaling.FeatureScaler`,
:func:`src.hmm_model.fit_gaussian_hmm`, :meth:`src.hmm_model.RegimeModel.filtered`)
and never re-implements or smooths it.

Causality protocol
------------------
1. Fit on a burn-in window that ends at the forecast origin.
2. Advance the forward filter one bar at a time with frozen parameters.  The
   posterior at ``t`` uses bars ``<= t``.
3. A refit at origin ``F`` writes probabilities only for rows ``>= F``; earlier
   rows keep the values produced by the model that already covered them.

Only filtered posteriors are exposed.  The smoother is never called, so a
forecast at ``t`` cannot depend on a bar after ``t``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..features import compute_features
from ..hmm_model import RegimeModel, fit_gaussian_hmm
from ..scaling import FeatureScaler
from .config import ExpectedReturnSettings
from .context import RegimeContext

LOGGER = logging.getLogger(__name__)

VOL_RANK_NAMES = (
    "LOW_VOL",
    "MID_LOW_VOL",
    "MID_HIGH_VOL",
    "HIGH_VOL",
    "EXTREME_VOL",
)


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


class ExpectedReturnRegimeProvider:
    """Gaussian HMM fitted causally and filtered forward, never smoothed."""

    def __init__(
        self, cfg: Optional[Config], settings: ExpectedReturnSettings
    ) -> None:
        self.cfg = cfg or load_config()
        self.settings = settings
        self.n_components = int(settings.regime.get("n_components", 4))
        self.burnin_bars = int(settings.regime.get("burnin_bars", 2000))
        self._features = None
        self._hmm_frame: Optional[pd.DataFrame] = None
        self._ready: Optional[np.ndarray] = None
        self._index: Optional[pd.DatetimeIndex] = None
        self._probs: Optional[pd.DataFrame] = None
        self._labels: Optional[pd.Series] = None
        self._ages: Optional[pd.Series] = None
        self._entropy: Optional[pd.Series] = None
        self._prob_transition: Optional[pd.Series] = None
        self._param_fit_index: Optional[np.ndarray] = None
        self.state_names: List[str] = []
        self.fit_history: List[RegimeFit] = []
        self._description = ""

    # -- preparation -----------------------------------------------------------
    def prepare(self, ohlcv: pd.DataFrame) -> None:
        bundle = compute_features(ohlcv, self.cfg)
        self._features = bundle
        self._hmm_frame = bundle.frame.loc[:, bundle.hmm_columns].copy()
        self._ready = np.isfinite(
            self._hmm_frame.to_numpy(dtype="float64")
        ).all(axis=1)
        self._index = ohlcv.index
        self._probs = pd.DataFrame(
            np.nan,
            index=self._index,
            columns=[f"state_{i}" for i in range(self.n_components)],
        )
        self._param_fit_index = np.full(len(self._index), -1, dtype="int64")
        self._labels = pd.Series(pd.NA, index=self._index, dtype="object")
        self._ages = pd.Series(np.nan, index=self._index, dtype="float64")
        self._entropy = pd.Series(np.nan, index=self._index, dtype="float64")
        self._prob_transition = pd.Series(np.nan, index=self._index, dtype="float64")

    @property
    def available(self) -> bool:
        return self._probs is not None and bool(
            np.isfinite(self._probs.to_numpy(dtype="float64")).any()
        )

    # -- fit -------------------------------------------------------------------
    def fit_at(self, origin_idx: int) -> RegimeFit:
        if self._hmm_frame is None or self._index is None:
            raise RuntimeError(
                "ExpectedReturnRegimeProvider.prepare() must be called first"
            )
        origin_idx = int(max(0, min(int(origin_idx), len(self._index) - 1)))
        cutoff = self._index[origin_idx]
        train_all = self._hmm_frame.loc[self._hmm_frame.index <= cutoff]
        train = train_all.loc[
            np.isfinite(train_all.to_numpy(dtype="float64")).all(axis=1)
        ]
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
        scaler.fit(
            train, fit_start=str(train.index[0]), fit_end=str(train.index[-1])
        )
        hmm_cfg = _HMMSettings(
            {
                "covariance_type": str(
                    self.settings.regime.get("covariance_type", "diag")
                ),
                "n_iter": int(self.settings.regime.get("n_iter", 100)),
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
                scaler.transform(train),
                self.n_components,
                cfg=hmm_cfg,
                verbose=False,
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
        usable = (
            self._hmm_frame.loc[self._ready]
            if self._ready is not None
            else self._hmm_frame
        )
        probs = model.filtered(usable)
        probs_df = pd.DataFrame(
            probs,
            index=usable.index,
            columns=[f"state_{i}" for i in range(self.n_components)],
        )
        probs_df = probs_df.loc[probs_df.index >= cutoff]
        self._probs.loc[probs_df.index, probs_df.columns] = probs_df.to_numpy()
        self._param_fit_index[origin_idx:] = origin_idx

        train_probs = probs_df.reindex(train.index)
        train_states = np.argmax(train_probs.to_numpy(dtype="float64"), axis=1)
        vol_column = None
        for candidate in (
            "realized_vol_1h",
            "realized_vol_annualized",
            "atr_percent",
        ):
            if self._features is not None and candidate in self._features.frame.columns:
                vol_column = candidate
                break
        if vol_column is not None:
            train_vol = pd.to_numeric(
                self._features.frame[vol_column], errors="coerce"
            ).reindex(train.index)
        else:  # pragma: no cover - compute_features always provides one
            train_vol = pd.Series(np.nan, index=train.index)
        means: Dict[int, float] = {}
        for state in range(self.n_components):
            mask = train_states == state
            if mask.any():
                value = train_vol.iloc[np.flatnonzero(mask)].mean()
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
        self._write_state_block(cutoff, np.asarray(hmm.transmat_, dtype="float64"))
        self._description = (
            f"Gaussian HMM, {self.n_components} states, "
            f"{self.settings.regime.get('covariance_type', 'diag')} covariance, "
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

    def _write_state_block(self, cutoff: Any, transmat: np.ndarray) -> None:
        """Write labels/age/entropy/switch-probability for rows at/after ``cutoff``."""
        if self._probs is None or self._labels is None or self._ages is None:
            return
        values = self._probs.to_numpy(dtype="float64")
        valid = np.isfinite(values).all(axis=1)
        states = np.full(len(values), -1, dtype="int64")
        if valid.any():
            states[valid] = np.argmax(values[valid], axis=1)
        ages = np.full(len(values), np.nan, dtype="float64")
        entropy = np.full(len(values), np.nan, dtype="float64")
        transition = np.full(len(values), np.nan, dtype="float64")
        diagonal = np.clip(np.diag(np.asarray(transmat, dtype="float64")), 0.0, 1.0)
        run = 0
        previous = None
        for i, state in enumerate(states):
            if state < 0:
                continue
            run = run + 1 if state == previous else 1
            ages[i] = float(run)
            previous = state
            safe = np.clip(values[i], 1e-12, 1.0)
            entropy[i] = float(-np.sum(safe * np.log(safe)))
            if state < diagonal.size:
                transition[i] = float(1.0 - np.dot(safe, diagonal))
        selected = self._probs.index >= cutoff
        self._labels.loc[selected] = [
            self.state_names[state] if state >= 0 else pd.NA for state in states[selected]
        ]
        self._ages.loc[selected] = ages[selected]
        self._entropy.loc[selected] = entropy[selected]
        self._prob_transition.loc[selected] = transition[selected]

    # -- read ------------------------------------------------------------------
    def context(self) -> Optional[RegimeContext]:
        if self._probs is None or self._labels is None or self._ages is None:
            return None
        if not bool(np.isfinite(self._probs.to_numpy(dtype="float64")).any()):
            return None
        return RegimeContext(
            probabilities=self._probs.copy(),
            labels=self._labels.copy(),
            ages=self._ages.copy(),
            entropy=(
                self._entropy.copy()
                if self._entropy is not None
                else pd.Series(np.nan, index=self._probs.index, dtype="float64")
            ),
            prob_transition=(
                self._prob_transition.copy()
                if self._prob_transition is not None
                else pd.Series(np.nan, index=self._probs.index, dtype="float64")
            ),
            state_names=list(self.state_names),
            fit_start=self.fit_history[-1].fit_start if self.fit_history else None,
            fit_end=self.fit_history[-1].fit_end if self.fit_history else None,
            model_description=self._description,
            filtered_is_prefix_stable=True,
        )

    def snapshot(self, at_index: int) -> Dict[str, Any]:
        """Filtered regime state at one positional row, or empty values."""
        out: Dict[str, Any] = {
            "hmm_regime": None,
            "hmm_regime_age": None,
            "hmm_prob_transition": None,
            "hmm_entropy": None,
            "hmm_probabilities": {},
        }
        if self._probs is None:
            return out
        at_index = int(max(0, min(int(at_index), len(self._probs) - 1)))
        row = self._probs.iloc[at_index]
        if row.isna().all():
            return out
        out["hmm_regime"] = (
            str(self._labels.iloc[at_index])
            if self._labels is not None and pd.notna(self._labels.iloc[at_index])
            else None
        )
        if self._ages is not None and pd.notna(self._ages.iloc[at_index]):
            out["hmm_regime_age"] = float(self._ages.iloc[at_index])
        if self._prob_transition is not None and pd.notna(
            self._prob_transition.iloc[at_index]
        ):
            out["hmm_prob_transition"] = float(self._prob_transition.iloc[at_index])
        if self._entropy is not None and pd.notna(self._entropy.iloc[at_index]):
            out["hmm_entropy"] = float(self._entropy.iloc[at_index])
        out["hmm_probabilities"] = {
            str(k): float(v) for k, v in row.items() if np.isfinite(v)
        }
        return out

    def fit_report(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "fit_history": [r.to_dict() for r in self.fit_history],
            "filtered_only": True,
            "state_names": list(self.state_names),
            "note": (
                "The HMM is independent of the return target and is fitted only on "
                "data ending at each forecast origin; probabilities are filtered "
                "(forward), never smoothed."
            ),
        }
