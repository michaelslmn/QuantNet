"""Forecast models for trend strength.

Model families
--------------
``persistence``
    A causal Markov baseline: the score forecast is the current score plus the
    training-mean change; direction and strength-change probabilities are
    empirical transition frequencies conditioned on the current direction /
    category.  It is the mandatory comparator: a learned model that cannot beat
    "the state persists" has not demonstrated anything.
``lightgbm`` / ``xgboost`` / ``catboost``
    Tabular gradient boosting on the causal base features.  Three heads per
    horizon: a score regressor, a 3-class strength-change classifier and a
    3-class direction classifier.
``lightgbm_regime``
    The same LightGBM design on ``base`` + filtered HMM features, so the HMM's
    incremental value can be measured on identical folds.
``tcn`` / ``lstm``
    Optional PyTorch sequence models with the same three heads.  Disabled by
    default; a missing PyTorch or a failed fit is reported, never faked.

Calibration and uncertainty
---------------------------
The last ``walk_forward.calibration_fraction`` of each training window is held
out **chronologically** and used for isotonic calibration of the class
probabilities (per class, then renormalised).  It is never used to choose
hyper-parameters and never contains out-of-sample rows.  The score interval is
the empirical 10th/90th percentile of held-out residuals, so it is a marginal
predictive interval; the reported ``forecast_uncertainty`` is that interval's
half-width divided by 1.2816 (a normal-equivalent standard deviation).

No model here writes to the ledger.  :mod:`src.trend_intelligence.walk_forward`
owns persistence and the outcome attachment.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .classification import category_from_score, strong_threshold_score
from .config import TrendSettings
from .context import TrendRegimeContext
from .features import feature_set_columns
from .targets import (
    DIRECTION_CLASSES,
    DIRECTION_CODE,
    STRENGTH_CLASSES,
    STRENGTH_CODE,
    HorizonTargets,
)

_NORMAL_80_Z = 1.2815515655446004


class TrendModelError(RuntimeError):
    """A model could not be fitted or could not predict."""


@dataclass
class FitReport:
    model_id: str
    version: str
    ok: bool
    message: str = ""
    train_start: Optional[str] = None
    train_end: Optional[str] = None
    n_train: int = 0
    fit_timestamp: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class _ProbCalibrator:
    """Per-class isotonic calibration followed by row renormalisation."""

    models: Dict[int, Any]
    active: bool
    n_classes: int
    notes: List[str] = field(default_factory=list)

    def apply(self, proba: np.ndarray) -> np.ndarray:
        out = np.asarray(proba, dtype="float64").copy()
        if not self.active:
            return _normalise(out)
        calibrated = np.zeros_like(out)
        for k, model in self.models.items():
            if k < out.shape[1]:
                calibrated[:, k] = model.predict(out[:, k])
        return _normalise(calibrated)


def _normalise(proba: np.ndarray) -> np.ndarray:
    out = np.asarray(proba, dtype="float64").copy()
    out[~np.isfinite(out)] = 0.0
    out = np.clip(out, 0.0, 1.0)
    rows = out.sum(axis=1, keepdims=True)
    empty = rows[:, 0] <= 0
    if np.any(empty):
        out[empty, :] = 1.0 / float(out.shape[1])
        rows = out.sum(axis=1, keepdims=True)
    return out / rows


def _expand_proba(estimator: Any, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Map an estimator's present-class probabilities into the full class axis."""
    proba = estimator.predict_proba(X)
    classes = np.asarray(getattr(estimator, "classes_", np.arange(proba.shape[1])), dtype="int64")
    out = np.zeros((len(X), n_classes), dtype="float64")
    for j, klass in enumerate(classes):
        if 0 <= int(klass) < n_classes:
            out[:, int(klass)] = proba[:, j]
    return _normalise(out)


def _direction_outcomes(
    probabilities: Sequence[float], origin_direction: Any
) -> tuple[float, float, float]:
    """Convert ``P(BEAR, NEUTRAL, BULL)`` into continuation / reversal / ranging.

    Continuation and reversal are only defined when the origin has a direction.
    A ranging origin gets ``NaN`` for both, because there is no trend to continue
    or reverse; ``P(ranging)`` is always ``P(NEUTRAL at t+h)``.  For a non-neutral
    origin the three numbers sum to one, which is why they are reported as one
    mutually exclusive set.  The strength event (strengthening / stable /
    weakening) is a *different* question and is never added to this set.
    """
    bear, neutral, bull = (float(v) for v in probabilities[:3])
    direction = str(origin_direction) if origin_direction is not None else "NEUTRAL"
    if direction == "BULL":
        return bull, bear, neutral
    if direction == "BEAR":
        return bear, bull, neutral
    return float("nan"), float("nan"), neutral


def _assemble_prediction(
    *,
    origin: int,
    horizon_bars: int,
    current_score: float,
    origin_direction: Any,
    predicted_score: float,
    sigma: float,
    q10: float,
    q90: float,
    strength_probabilities: Sequence[float],
    direction_probabilities: Sequence[float],
    thresholds: Sequence[float],
    categories: Sequence[str],
    calibration_active: bool,
    model_notes: str,
) -> Dict[str, Any]:
    """One forecast row in the shared schema used by every model family."""
    score = float(np.clip(predicted_score, 0.0, 100.0))
    strength = _normalise(np.asarray(strength_probabilities, dtype="float64").reshape(1, -1))[0]
    direction = _normalise(np.asarray(direction_probabilities, dtype="float64").reshape(1, -1))[0]
    continuation, reversal, ranging = _direction_outcomes(direction, origin_direction)
    predicted_direction = DIRECTION_CLASSES[int(np.argmax(direction))]
    category = category_from_score(score, thresholds, categories)
    return {
        "origin_index": int(origin),
        "horizon_bars": int(horizon_bars),
        "forecast_score": score,
        "forecast_category": category,
        "predicted_direction": predicted_direction,
        "forecast_uncertainty": float(sigma),
        "interval_low": float(np.clip(score + q10, 0.0, 100.0)),
        "interval_high": float(np.clip(score + q90, 0.0, 100.0)),
        "prob_weakening": float(strength[STRENGTH_CODE["weakening"]]),
        "prob_stable": float(strength[STRENGTH_CODE["stable"]]),
        "prob_strengthening": float(strength[STRENGTH_CODE["strengthening"]]),
        "prob_bear": float(direction[DIRECTION_CODE["BEAR"]]),
        "prob_neutral": float(direction[DIRECTION_CODE["NEUTRAL"]]),
        "prob_bull": float(direction[DIRECTION_CODE["BULL"]]),
        "prob_continuation": float(continuation),
        "prob_reversal": float(reversal),
        "prob_ranging": float(ranging),
        "expected_delta_score": score - float(current_score),
        "calibration_active": bool(calibration_active),
        "model_notes": model_notes,
    }


def _fit_calibrator(
    proba: np.ndarray,
    labels: np.ndarray,
    settings: TrendSettings,
    *,
    min_rows: int,
) -> _ProbCalibrator:
    from sklearn.isotonic import IsotonicRegression

    n_classes = proba.shape[1]
    notes: List[str] = []
    if len(labels) < int(min_rows):
        notes.append(
            f"calibration skipped: {len(labels)} held-out rows < {int(min_rows)}"
        )
        return _ProbCalibrator(models={}, active=False, n_classes=n_classes, notes=notes)
    models: Dict[int, Any] = {}
    for klass in range(n_classes):
        target = (labels == klass).astype("float64")
        if target.sum() < 20 or target.sum() > len(target) - 20:
            notes.append(
                f"class {klass} has {int(target.sum())} positives; isotonic not fitted for it"
            )
            continue
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(proba[:, klass], target)
        models[klass] = model
    if not models:
        notes.append("calibration fell back to raw probabilities")
        return _ProbCalibrator(models={}, active=False, n_classes=n_classes, notes=notes)
    return _ProbCalibrator(models=models, active=True, n_classes=n_classes, notes=notes)


# --------------------------------------------------------------------------------------
# Gradient-boosting heads
# --------------------------------------------------------------------------------------
def _lgbm_regressor(params: Mapping[str, Any]) -> Any:
    import lightgbm as lgb

    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=int(params.get("n_estimators", 200)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        num_leaves=int(params.get("num_leaves", 31)),
        min_child_samples=int(params.get("min_child_samples", 40)),
        subsample=float(params.get("subsample", 0.8)),
        subsample_freq=1,
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _lgbm_classifier(params: Mapping[str, Any], n_classes: int) -> Any:
    import lightgbm as lgb

    return lgb.LGBMClassifier(
        objective="multiclass" if n_classes > 2 else "binary",
        num_class=n_classes if n_classes > 2 else None,
        n_estimators=int(params.get("n_estimators", 200)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        num_leaves=int(params.get("num_leaves", 31)),
        min_child_samples=int(params.get("min_child_samples", 40)),
        subsample=float(params.get("subsample", 0.8)),
        subsample_freq=1,
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _xgb_regressor(params: Mapping[str, Any]) -> Any:
    import xgboost as xgb

    return xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=int(params.get("n_estimators", 200)),
        max_depth=int(params.get("max_depth", 4)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        subsample=float(params.get("subsample", 0.8)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        min_child_weight=float(params.get("min_child_weight", 5)),
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def _xgb_classifier(params: Mapping[str, Any], n_classes: int) -> Any:
    import xgboost as xgb

    return xgb.XGBClassifier(
        objective="multi:softprob" if n_classes > 2 else "binary:logistic",
        num_class=n_classes if n_classes > 2 else None,
        n_estimators=int(params.get("n_estimators", 200)),
        max_depth=int(params.get("max_depth", 4)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        subsample=float(params.get("subsample", 0.8)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        min_child_weight=float(params.get("min_child_weight", 5)),
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def _cat_regressor(params: Mapping[str, Any]) -> Any:
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        iterations=int(params.get("iterations", 250)),
        depth=int(params.get("depth", 4)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        l2_leaf_reg=float(params.get("l2_leaf_reg", 3.0)),
        loss_function="RMSE",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


def _cat_classifier(params: Mapping[str, Any], n_classes: int) -> Any:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=int(params.get("iterations", 250)),
        depth=int(params.get("depth", 4)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        l2_leaf_reg=float(params.get("l2_leaf_reg", 3.0)),
        loss_function="MultiClass" if n_classes > 2 else "Logloss",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


def _make_heads(kind: str, params: Mapping[str, Any], n_direction: int, n_strength: int):
    if kind == "lightgbm":
        return (
            _lgbm_regressor(params),
            _lgbm_classifier(params, n_strength),
            _lgbm_classifier(params, n_direction),
        )
    if kind == "xgboost":
        return (
            _xgb_regressor(params),
            _xgb_classifier(params, n_strength),
            _xgb_classifier(params, n_direction),
        )
    if kind == "catboost":
        return (
            _cat_regressor(params),
            _cat_classifier(params, n_strength),
            _cat_classifier(params, n_direction),
        )
    raise ValueError(f"unknown tabular model kind {kind!r}")


def _library_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for name in ("lightgbm", "xgboost", "catboost", "torch", "sklearn"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", None)
        except Exception:
            versions[name] = None
    return versions


# --------------------------------------------------------------------------------------
# Training-row selection
# --------------------------------------------------------------------------------------
def _training_indices(
    features: pd.DataFrame,
    target: pd.DataFrame,
    fit_origin: int,
    horizon_bars: int,
    settings: TrendSettings,
) -> np.ndarray:
    """Positions usable for training at ``fit_origin`` for one horizon.

    The last row is ``fit_origin - horizon`` so every training label has matured
    strictly before the parameters are used.  Expanding/fixed windows and the
    configured refit cadence are applied outside this function.
    """
    limit = int(fit_origin) - int(horizon_bars)
    if limit <= 0:
        return np.zeros(0, dtype="int64")
    train_window = str(settings.walk_forward.get("train_window", "expanding"))
    max_train = settings.walk_forward.get("max_train_bars")
    start = 0
    if train_window == "fixed" and max_train:
        start = max(0, limit - int(max_train) + 1)
    positions = np.arange(start, min(limit + 1, len(features)), dtype="int64")
    if positions.size == 0:
        return positions

    target_values = target.iloc[positions]
    feature_values = features.iloc[positions]
    mask = (
        np.isfinite(pd.to_numeric(target_values["target_score"], errors="coerce").to_numpy(dtype="float64"))
        & target_values["target_direction"].notna().to_numpy()
        & target_values["target_strength_event"].notna().to_numpy()
        & feature_values.notna().any(axis=1).to_numpy()
    )
    return positions[mask]


def _chronological_split(
    indices: np.ndarray, settings: TrendSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Split into (fit, calibration) without shuffling."""
    if indices.size == 0:
        return indices, indices
    fraction = float(settings.walk_forward.get("calibration_fraction", 0.2))
    min_cal = int(settings.walk_forward.get("min_calibration_rows", 300))
    if fraction <= 0:
        return indices, np.zeros(0, dtype="int64")
    n_cal = max(min_cal, int(round(indices.size * fraction)))
    if n_cal >= indices.size:
        return indices, np.zeros(0, dtype="int64")
    return indices[:-n_cal], indices[-n_cal:]


# --------------------------------------------------------------------------------------
# Base model
# --------------------------------------------------------------------------------------
class BaseTrendModel:
    model_id = "base"
    feature_set = "base"
    requires_regime = False

    def __init__(self, settings: TrendSettings) -> None:
        self.settings = settings
        self.report: Optional[FitReport] = None
        # Each horizon is a separate head with its own maturity bound: the 1h head
        # may train on rows up to ``fit_origin - 4`` while the 24h head stops at
        # ``fit_origin - 96``.  A single shared report would misstate the training
        # window for every horizon but the shortest, so provenance is per horizon.
        self.horizon_reports: Dict[int, FitReport] = {}
        self.version = "0"
        self._notes: List[str] = []
        self.thresholds: List[float] = [
            float(t) for t in settings.classification.get("thresholds", [])
        ]
        self.categories: List[str] = list(settings.categories)

    # -- helpers ---------------------------------------------------------------
    def _columns(self, features: pd.DataFrame) -> List[str]:
        return feature_set_columns(features, self.feature_set)

    def _matrix(self, features: pd.DataFrame, positions: Sequence[int]) -> np.ndarray:
        columns = self._columns(features)
        return features.iloc[list(positions)].loc[:, columns].to_numpy(dtype="float64")

    def _new_report(
        self,
        ok: bool,
        message: str,
        indices: Sequence[int],
        features: pd.DataFrame,
    ) -> FitReport:
        train_start = str(features.index[indices[0]]) if len(indices) else None
        train_end = str(features.index[indices[-1]]) if len(indices) else None
        return FitReport(
            model_id=self.model_id,
            version=self.version,
            ok=ok,
            message=message,
            train_start=train_start,
            train_end=train_end,
            n_train=int(len(indices)),
            fit_timestamp=datetime.now(timezone.utc).isoformat(),
            notes=list(self._notes),
        )

    def report_for(self, horizon_bars: int) -> Optional[FitReport]:
        """The fit report for one horizon head, falling back to the model report."""
        return self.horizon_reports.get(int(horizon_bars), self.report)

    # -- interface -------------------------------------------------------------
    def fit(
        self,
        features: pd.DataFrame,
        state: pd.DataFrame,
        targets: Mapping[int, HorizonTargets],
        fit_origin: int,
        regime: Optional[TrendRegimeContext] = None,
        *,
        thresholds: Optional[Sequence[float]] = None,
    ) -> FitReport:
        raise NotImplementedError

    def predict(
        self,
        features: pd.DataFrame,
        state: pd.DataFrame,
        origins: Sequence[int],
        horizons: Sequence[int],
        regime: Optional[TrendRegimeContext] = None,
    ) -> pd.DataFrame:
        raise NotImplementedError


# --------------------------------------------------------------------------------------
# Markov / persistence baseline
# --------------------------------------------------------------------------------------
class PersistenceModel(BaseTrendModel):
    model_id = "persistence"
    feature_set = "base"

    def __init__(self, settings: TrendSettings) -> None:
        super().__init__(settings)
        self.version = "markov-1.0"
        self._delta_mean: Dict[int, float] = {}
        self._direction_matrix: Dict[int, np.ndarray] = {}
        self._strength_matrix: Dict[int, np.ndarray] = {}
        self._sigma: Dict[int, float] = {}
        self._category_codes: Dict[int, np.ndarray] = {}

    def fit(
        self,
        features: pd.DataFrame,
        state: pd.DataFrame,
        targets: Mapping[int, HorizonTargets],
        fit_origin: int,
        regime: Optional[TrendRegimeContext] = None,
        *,
        thresholds: Optional[Sequence[float]] = None,
    ) -> FitReport:
        self._notes = []
        if thresholds is not None:
            self.thresholds = [float(t) for t in thresholds]
        minimum = int(self.settings.walk_forward.get("min_train_bars", 500))
        categories = list(self.settings.categories)
        used: List[int] = []
        fitted: List[int] = []
        for horizon, target in targets.items():
            indices = _training_indices(features, target.frame, fit_origin, horizon, self.settings)
            self.horizon_reports[int(horizon)] = self._new_report(
                indices.size >= minimum,
                (
                    "Markov baseline fitted"
                    if indices.size >= minimum
                    else f"{indices.size} training rows < {minimum}"
                ),
                indices,
                features,
            )
            if indices.size < minimum:
                self._notes.append(
                    f"{horizon} bars: {indices.size} training rows < {minimum}"
                )
                self._delta_mean[horizon] = 0.0
                self._direction_matrix[horizon] = np.full((3, 3), 1.0 / 3.0)
                self._strength_matrix[horizon] = np.full(
                    (len(categories), 3), 1.0 / 3.0
                )
                self._sigma[horizon] = 5.0
                continue
            fitted.append(int(horizon))
            used.extend(indices.tolist())
            horizon_frame = target.frame.iloc[indices]
            delta = pd.to_numeric(horizon_frame["target_delta_score"], errors="coerce")
            self._delta_mean[horizon] = float(delta.mean()) if delta.notna().any() else 0.0
            residual = delta - self._delta_mean[horizon]
            self._sigma[horizon] = float(residual.std(ddof=1)) if residual.notna().sum() > 2 else 5.0

            current_dir = state.iloc[indices]["trend_direction"].map(DIRECTION_CODE)
            future_dir = horizon_frame["target_direction_code"]
            matrix = np.full((3, 3), 1.0 / 3.0)
            for origin_class in range(3):
                mask = current_dir == origin_class
                if mask.sum() >= 5:
                    counts = future_dir[mask].value_counts()
                    row = np.zeros(3)
                    for klass, count in counts.items():
                        if pd.notna(klass):
                            row[int(klass)] = float(count)
                    if row.sum() > 0:
                        matrix[origin_class] = row / row.sum()
            self._direction_matrix[horizon] = matrix

            categories = list(self.settings.categories)
            current_cat = state.iloc[indices]["trend_category"]
            strength_matrix = np.full((len(categories), 3), 1.0 / 3.0)
            for cat_index, cat in enumerate(categories):
                mask = current_cat == cat
                if mask.sum() >= 5:
                    counts = horizon_frame.loc[mask, "target_strength_code"].value_counts()
                    row = np.zeros(3)
                    for klass, count in counts.items():
                        if pd.notna(klass):
                            row[int(klass)] = float(count)
                    if row.sum() > 0:
                        strength_matrix[cat_index] = row / row.sum()
            self._strength_matrix[horizon] = strength_matrix

        self.report = self._new_report(
            bool(fitted),
            (
                "Markov baseline fitted"
                if len(fitted) == len(list(targets))
                else f"Markov baseline fitted for {len(fitted)}/{len(list(targets))} horizons"
            ),
            np.asarray(sorted(set(used)), dtype="int64"),
            features,
        )
        self.report.notes.extend(self._notes)
        self.report.notes.append(f"horizons fitted: {sorted(fitted)}")
        return self.report

    def predict(
        self,
        features: pd.DataFrame,
        state: pd.DataFrame,
        origins: Sequence[int],
        horizons: Sequence[int],
        regime: Optional[TrendRegimeContext] = None,
    ) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        categories = list(self.settings.categories)
        for origin in origins:
            origin = int(origin)
            current_score = float(state.iloc[origin]["trend_score"])
            current_dir = state.iloc[origin]["trend_direction"]
            current_cat = state.iloc[origin]["trend_category"]
            cat_index = categories.index(current_cat) if current_cat in categories else 0
            for horizon in horizons:
                horizon = int(horizon)
                delta = self._delta_mean.get(horizon, 0.0)
                score = float(np.clip(current_score + delta, 0.0, 100.0))
                direction_probs = self._direction_matrix.get(horizon, np.full((3, 3), 1 / 3))[
                    DIRECTION_CODE.get(str(current_dir), 1)
                ]
                strength_probs = self._strength_matrix.get(
                    horizon, np.full((len(categories), 3), 1 / 3)
                )[cat_index]
                sigma = float(self._sigma.get(horizon, 5.0))
                rows.append(
                    _assemble_prediction(
                        origin=origin,
                        horizon_bars=horizon,
                        current_score=current_score,
                        origin_direction=current_dir,
                        predicted_score=score,
                        sigma=sigma,
                        q10=-1.2816 * sigma,
                        q90=1.2816 * sigma,
                        strength_probabilities=strength_probs,
                        direction_probabilities=direction_probs,
                        thresholds=self.thresholds,
                        categories=self.categories,
                        calibration_active=False,
                        model_notes="; ".join(self.report.notes) if self.report else "",
                    )
                )
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Tabular gradient boosting
# --------------------------------------------------------------------------------------
class TabularTrendModel(BaseTrendModel):
    kind = "lightgbm"

    def __init__(self, settings: TrendSettings) -> None:
        super().__init__(settings)
        self.kind = self.kind
        self._params: Dict[str, Any] = dict(settings.models.get(self.model_id, {}))
        versions = _library_versions()
        if self.kind == "lightgbm":
            self.version = f"lgbm-{versions.get('lightgbm') or 'missing'}"
        elif self.kind == "xgboost":
            self.version = f"xgb-{versions.get('xgboost') or 'missing'}"
        else:
            self.version = f"cat-{versions.get('catboost') or 'missing'}"
        self._heads: Dict[int, tuple] = {}
        self._calibrators: Dict[int, Dict[str, _ProbCalibrator]] = {}
        self._sigma: Dict[int, float] = {}
        self._residual_quantiles: Dict[int, tuple] = {}
        self._features_used: List[str] = []

    def fit(
        self,
        features: pd.DataFrame,
        state: pd.DataFrame,
        targets: Mapping[int, HorizonTargets],
        fit_origin: int,
        regime: Optional[TrendRegimeContext] = None,
        *,
        thresholds: Optional[Sequence[float]] = None,
    ) -> FitReport:
        self._notes = []
        if thresholds is not None:
            self.thresholds = [float(t) for t in thresholds]
        minimum = int(self.settings.walk_forward.get("min_train_bars", 500))
        used: List[int] = []
        for horizon, target in targets.items():
            indices = _training_indices(features, target.frame, fit_origin, horizon, self.settings)
            if indices.size < minimum:
                self._notes.append(f"{horizon} bars: {indices.size} rows < {minimum}; skipped")
                continue
            fit_idx, cal_idx = _chronological_split(indices, self.settings)
            if fit_idx.size < max(100, minimum // 2):
                self._notes.append(
                    f"{horizon} bars: only {fit_idx.size} fit rows after the calibration split"
                )
                continue
            used.extend(fit_idx.tolist())

            X = self._matrix(features, fit_idx)
            y_score = pd.to_numeric(
                target.frame.iloc[fit_idx]["target_score"], errors="coerce"
            ).to_numpy(dtype="float64")
            y_strength = target.frame.iloc[fit_idx]["target_strength_code"].to_numpy(dtype="int64")
            y_direction = target.frame.iloc[fit_idx]["target_direction_code"].to_numpy(dtype="int64")

            reg, clf_strength, clf_direction = _make_heads(
                self.kind, self._params, len(DIRECTION_CLASSES), len(STRENGTH_CLASSES)
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    reg.fit(X, y_score)
                    clf_strength.fit(X, y_strength)
                    clf_direction.fit(X, y_direction)
            except Exception as exc:  # noqa: BLE001 - isolated per horizon
                self._notes.append(
                    f"{horizon} bars: {type(exc).__name__}: {exc}"
                )
                continue
            self._heads[horizon] = (reg, clf_strength, clf_direction)
            self.horizon_reports[int(horizon)] = self._new_report(
                True,
                "fitted",
                fit_idx,
                features,
            )

            # Held-out residuals and isotonic maps from the chronological tail.
            if cal_idx.size:
                Xc = self._matrix(features, cal_idx)
                pred = np.asarray(reg.predict(Xc), dtype="float64")
                actual = pd.to_numeric(
                    target.frame.iloc[cal_idx]["target_score"], errors="coerce"
                ).to_numpy(dtype="float64")
                residual = actual - pred
                finite = np.isfinite(residual)
                if finite.sum() >= 30:
                    sigma = float(np.std(residual[finite], ddof=1))
                    q10, q90 = np.quantile(residual[finite], [0.10, 0.90])
                    self._sigma[horizon] = max(sigma, 0.5)
                    self._residual_quantiles[horizon] = (float(q10), float(q90))
                else:
                    self._sigma[horizon] = 5.0
                    self._residual_quantiles[horizon] = (-8.0, 8.0)

                p_strength = _expand_proba(
                    clf_strength, Xc, len(STRENGTH_CLASSES)
                )
                p_direction = _expand_proba(
                    clf_direction, Xc, len(DIRECTION_CLASSES)
                )
                min_cal = int(self.settings.walk_forward.get("min_calibration_rows", 300))
                self._calibrators[horizon] = {
                    "strength": _fit_calibrator(
                        p_strength,
                        target.frame.iloc[cal_idx]["target_strength_code"].to_numpy(dtype="int64"),
                        self.settings,
                        min_rows=min_cal,
                    ),
                    "direction": _fit_calibrator(
                        p_direction,
                        target.frame.iloc[cal_idx]["target_direction_code"].to_numpy(dtype="int64"),
                        self.settings,
                        min_rows=min_cal,
                    ),
                }
            else:
                self._sigma[horizon] = 5.0
                self._residual_quantiles[horizon] = (-8.0, 8.0)
                self._calibrators[horizon] = {
                    "strength": _ProbCalibrator({}, False, 3, ["no calibration rows"]),
                    "direction": _ProbCalibrator({}, False, 3, ["no calibration rows"]),
                }

        self._features_used = self._columns(features)
        ok = bool(self._heads)
        message = "" if ok else "; ".join(self._notes) or "no horizon could be fitted"
        self.report = self._new_report(ok, message, np.asarray(sorted(set(used)), dtype="int64"), features)
        self.report.notes.extend(self._notes)
        return self.report

    def predict(
        self,
        features: pd.DataFrame,
        state: pd.DataFrame,
        origins: Sequence[int],
        horizons: Sequence[int],
        regime: Optional[TrendRegimeContext] = None,
    ) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for horizon in horizons:
            horizon = int(horizon)
            heads = self._heads.get(horizon)
            if heads is None:
                continue
            reg, clf_strength, clf_direction = heads
            X = self._matrix(features, origins)
            score = np.clip(np.asarray(reg.predict(X), dtype="float64"), 0.0, 100.0)
            p_strength = _expand_proba(clf_strength, X, len(STRENGTH_CLASSES))
            p_direction = _expand_proba(clf_direction, X, len(DIRECTION_CLASSES))
            calibrators = self._calibrators.get(horizon, {})
            if calibrators:
                p_strength = calibrators["strength"].apply(p_strength)
                p_direction = calibrators["direction"].apply(p_direction)
            sigma = float(self._sigma.get(horizon, 5.0))
            q10, q90 = self._residual_quantiles.get(horizon, (-8.0, 8.0))
            for position, origin in enumerate(origins):
                origin = int(origin)
                current_score = float(state.iloc[origin]["trend_score"])
                rows.append(
                    _assemble_prediction(
                        origin=origin,
                        horizon_bars=horizon,
                        current_score=current_score,
                        origin_direction=state.iloc[origin]["trend_direction"],
                        predicted_score=float(score[position]),
                        sigma=sigma,
                        q10=float(q10),
                        q90=float(q90),
                        strength_probabilities=p_strength[position],
                        direction_probabilities=p_direction[position],
                        thresholds=self.thresholds,
                        categories=self.categories,
                        calibration_active=bool(
                            calibrators and calibrators["strength"].active
                        ),
                        model_notes="; ".join(self.report.notes) if self.report else "",
                    )
                )
        return pd.DataFrame(rows)


class LightGBMModel(TabularTrendModel):
    model_id = "lightgbm"
    kind = "lightgbm"


class XGBoostModel(TabularTrendModel):
    model_id = "xgboost"
    kind = "xgboost"


class CatBoostModel(TabularTrendModel):
    model_id = "catboost"
    kind = "catboost"


class LightGBMRegimeModel(TabularTrendModel):
    model_id = "lightgbm_regime"
    kind = "lightgbm"
    feature_set = "regime"
    requires_regime = True


# --------------------------------------------------------------------------------------
# Optional sequence models (PyTorch)
# --------------------------------------------------------------------------------------
class TorchSequenceModel(BaseTrendModel):
    """TCN or LSTM with three heads, trained chronologically.

    Implemented only if PyTorch is importable.  The scaler (median impute +
    standardisation) is fitted on the training slice, sequences end at the origin,
    and early stopping uses the last 15% of the fit slice.  Disabled by default.
    """

    kind = "tcn"

    def __init__(self, settings: TrendSettings) -> None:
        super().__init__(settings)
        self.version = f"{self.kind}-1.0"
        self._nets: Dict[int, Any] = {}
        self._medians: Optional[np.ndarray] = None
        self._means: Optional[np.ndarray] = None
        self._stds: Optional[np.ndarray] = None
        self._seq_len = int(settings.models.get(self.model_id, {}).get("seq_len", 32))
        self._sigma: Dict[int, float] = {}
        self._dim = 0

    # -- preprocessing ---------------------------------------------------------
    def _fit_scaler(self, matrix: np.ndarray) -> np.ndarray:
        medians = np.nanmedian(matrix, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        filled = np.where(np.isfinite(matrix), matrix, medians)
        means = filled.mean(axis=0)
        stds = filled.std(axis=0)
        stds = np.where(stds > 1e-9, stds, 1.0)
        self._medians, self._means, self._stds = medians, means, stds
        self._dim = matrix.shape[1]
        return (filled - means) / stds

    def _transform(self, matrix: np.ndarray) -> np.ndarray:
        if self._medians is None or self._means is None or self._stds is None:
            raise TrendModelError("scaler is not fitted")
        filled = np.where(np.isfinite(matrix), matrix, self._medians)
        return (filled - self._means) / self._stds

    def _sequences(self, scaled: np.ndarray, positions: Sequence[int]) -> np.ndarray:
        seq_len = self._seq_len
        out = np.zeros((len(positions), seq_len, scaled.shape[1]), dtype="float32")
        for row, position in enumerate(positions):
            position = int(position)
            start = max(0, position - seq_len + 1)
            window = scaled[start : position + 1]
            if len(window) < seq_len:
                pad = np.repeat(window[:1], seq_len - len(window), axis=0)
                window = np.concatenate([pad, window], axis=0)
            out[row] = window[-seq_len:]
        return out

    def _build_net(self) -> Any:
        import torch
        from torch import nn

        kind = self.kind
        params = self.settings.models.get(self.model_id, {})
        input_dim = self._dim

        if kind == "tcn":
            channels = int(params.get("channels", 16))
            kernel = int(params.get("kernel_size", 3))
            dilations = [int(d) for d in params.get("dilations", [1, 2, 4])]
            layers: List[Any] = []
            in_channels = input_dim
            for dilation in dilations:
                padding = dilation * (kernel - 1) // 2
                layers.append(
                    nn.Conv1d(
                        in_channels,
                        channels,
                        kernel_size=kernel,
                        dilation=dilation,
                        padding=padding,
                    )
                )
                layers.append(nn.ReLU())
                in_channels = channels
            encoder: Any = nn.Sequential(*layers)
        else:
            hidden = int(params.get("hidden", 32))
            n_layers = int(params.get("layers", 1))
            encoder = nn.LSTM(input_dim, hidden, num_layers=n_layers, batch_first=True)
            channels = hidden

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = encoder
                self.head_score = nn.Linear(channels, 1)
                self.head_strength = nn.Linear(channels, len(STRENGTH_CLASSES))
                self.head_direction = nn.Linear(channels, len(DIRECTION_CLASSES))

            def forward(self, x):  # noqa: ANN001 - torch module
                if isinstance(self.encoder, nn.LSTM):
                    encoded, _ = self.encoder(x)
                    pooled = encoded[:, -1, :]
                else:
                    encoded = self.encoder(x.transpose(1, 2))
                    pooled = encoded[:, :, -1]
                return (
                    self.head_score(pooled).squeeze(-1),
                    self.head_strength(pooled),
                    self.head_direction(pooled),
                )

        return Net()

    def fit(
        self,
        features: pd.DataFrame,
        state: pd.DataFrame,
        targets: Mapping[int, HorizonTargets],
        fit_origin: int,
        regime: Optional[TrendRegimeContext] = None,
        *,
        thresholds: Optional[Sequence[float]] = None,
    ) -> FitReport:
        try:
            import torch
        except Exception as exc:  # pragma: no cover - optional dependency
            self.report = self._new_report(False, f"PyTorch unavailable: {exc}", [], features)
            return self.report

        self._notes = []
        if thresholds is not None:
            self.thresholds = [float(t) for t in thresholds]
        minimum = int(self.settings.walk_forward.get("min_train_bars", 500))
        # One scaler across every horizon uses only rows whose labels matured by the
        # fit origin, so it cannot see the future.
        limit = int(fit_origin) - max(int(h) for h in targets)
        base_positions = np.arange(0, max(0, limit + 1), dtype="int64")
        if base_positions.size < minimum:
            self.report = self._new_report(
                False,
                f"only {base_positions.size} rows before the largest horizon",
                base_positions,
                features,
            )
            return self.report
        raw = self._matrix(features, base_positions)
        scaled = self._fit_scaler(raw)

        used: List[int] = []
        for horizon, target in targets.items():
            indices = _training_indices(features, target.frame, fit_origin, horizon, self.settings)
            if indices.size < minimum:
                self._notes.append(f"{horizon} bars: {indices.size} rows < {minimum}")
                continue
            fit_idx, cal_idx = _chronological_split(indices, self.settings)
            if fit_idx.size < max(200, minimum // 2):
                continue
            used.extend(fit_idx.tolist())
            X = self._sequences(scaled, fit_idx)
            y_score = pd.to_numeric(
                target.frame.iloc[fit_idx]["target_score"], errors="coerce"
            ).to_numpy(dtype="float32") / 100.0
            y_strength = target.frame.iloc[fit_idx]["target_strength_code"].to_numpy(dtype="int64")
            y_direction = target.frame.iloc[fit_idx]["target_direction_code"].to_numpy(dtype="int64")

            net = self._build_net()
            params = self.settings.models.get(self.model_id, {})
            epochs = int(params.get("epochs", 30))
            batch = int(params.get("batch_size", 256))
            lr = float(params.get("learning_rate", 1e-3))
            patience = int(params.get("patience", 5))
            optimiser = torch.optim.Adam(net.parameters(), lr=lr)
            mse = torch.nn.MSELoss()
            ce = torch.nn.CrossEntropyLoss()
            n = len(X)
            val_n = max(1, int(round(n * 0.15)))
            train_n = n - val_n
            if train_n <= 0:
                continue
            X_train = torch.from_numpy(X[:train_n])
            X_val = torch.from_numpy(X[train_n:])
            s_train = torch.from_numpy(y_score[:train_n])
            s_val = torch.from_numpy(y_score[train_n:])
            st_train = torch.from_numpy(y_strength[:train_n])
            st_val = torch.from_numpy(y_strength[train_n:])
            d_train = torch.from_numpy(y_direction[:train_n])
            d_val = torch.from_numpy(y_direction[train_n:])
            best = float("inf")
            best_state = None
            stalled = 0
            for _ in range(epochs):
                net.train()
                permutation = torch.randperm(train_n)
                for start in range(0, train_n, batch):
                    selection = permutation[start : start + batch]
                    optimiser.zero_grad()
                    pred_score, pred_strength, pred_direction = net(X_train[selection])
                    loss = (
                        mse(pred_score, s_train[selection])
                        + ce(pred_strength, st_train[selection])
                        + ce(pred_direction, d_train[selection])
                    )
                    loss.backward()
                    optimiser.step()
                net.eval()
                with torch.no_grad():
                    pred_score, pred_strength, pred_direction = net(X_val)
                    val = float(
                        mse(pred_score, s_val)
                        + ce(pred_strength, st_val)
                        + ce(pred_direction, d_val)
                    )
                if val < best - 1e-5:
                    best = val
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    stalled = 0
                else:
                    stalled += 1
                    if stalled >= patience:
                        break
            if best_state is not None:
                net.load_state_dict(best_state)
            self._nets[horizon] = net
            self.horizon_reports[int(horizon)] = self._new_report(
                True,
                "fitted",
                fit_idx,
                features,
            )
            if cal_idx.size:
                with torch.no_grad():
                    net.eval()
                    pred = net(torch.from_numpy(self._sequences(scaled, cal_idx)))[0].numpy() * 100.0
                actual = pd.to_numeric(
                    target.frame.iloc[cal_idx]["target_score"], errors="coerce"
                ).to_numpy(dtype="float64")
                residual = actual - pred
                finite = np.isfinite(residual)
                self._sigma[horizon] = (
                    float(np.std(residual[finite], ddof=1)) if finite.sum() > 2 else 8.0
                )
            else:
                self._sigma[horizon] = 8.0

        ok = bool(self._nets)
        self.report = self._new_report(
            ok,
            "" if ok else "; ".join(self._notes) or "no horizon could be fitted",
            np.asarray(sorted(set(used)), dtype="int64"),
            features,
        )
        self.report.notes.extend(self._notes)
        return self.report

    def predict(
        self,
        features: pd.DataFrame,
        state: pd.DataFrame,
        origins: Sequence[int],
        horizons: Sequence[int],
        regime: Optional[TrendRegimeContext] = None,
    ) -> pd.DataFrame:
        import torch

        if not self._nets:
            return pd.DataFrame()
        # The network was trained on a standardized matrix; rebuild it from the
        # stored scaler.  Sequences are indexed by absolute position, so origins
        # before the training window still get the correct trailing context.
        positions = np.arange(0, len(features), dtype="int64")
        scaled = self._transform(self._matrix(features, positions))
        rows: List[Dict[str, Any]] = []
        for horizon, net in self._nets.items():
            if int(horizon) not in set(int(h) for h in horizons):
                continue
            net.eval()
            with torch.no_grad():
                score, strength_logits, direction_logits = net(
                    torch.from_numpy(self._sequences(scaled, origins))
                )
            score = np.clip(score.numpy() * 100.0, 0.0, 100.0)
            p_strength = _normalise(torch.softmax(strength_logits, dim=1).numpy())
            p_direction = _normalise(torch.softmax(direction_logits, dim=1).numpy())
            sigma = float(self._sigma.get(int(horizon), 8.0))
            for position, origin in enumerate(origins):
                origin = int(origin)
                current_score = float(state.iloc[origin]["trend_score"])
                rows.append(
                    _assemble_prediction(
                        origin=origin,
                        horizon_bars=int(horizon),
                        current_score=current_score,
                        origin_direction=state.iloc[origin]["trend_direction"],
                        predicted_score=float(score[position]),
                        sigma=sigma,
                        q10=-1.2816 * sigma,
                        q90=1.2816 * sigma,
                        strength_probabilities=p_strength[position],
                        direction_probabilities=p_direction[position],
                        thresholds=self.thresholds,
                        categories=self.categories,
                        calibration_active=False,
                        model_notes="; ".join(self.report.notes) if self.report else "",
                    )
                )
        return pd.DataFrame(rows)


class TCNModel(TorchSequenceModel):
    model_id = "tcn"
    kind = "tcn"


class LSTMModel(TorchSequenceModel):
    model_id = "lstm"
    kind = "lstm"
