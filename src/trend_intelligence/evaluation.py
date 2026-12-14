"""Evaluation metrics for trend-strength forecasts.

The metrics are grouped by the question they answer, because pooling them would
hide the distinction the brief cares about:

* **Regression** -- how close is the 0-100 score?  MAE, RMSE, R², Spearman
  rank correlation, and the accuracy of the *sign of the change* (a forecast can
  be close in level and still get the direction of the move wrong).
* **Classification** -- does the predicted category / direction / strength event
  match?  Accuracy, macro-F1, balanced accuracy, a confusion matrix and
  per-class precision/recall.
* **Probability** -- are the numbers calibrated?  Multi-class Brier, log loss,
  expected calibration error (top-1 confidence) and reliability tables.  Only
  the mutually exclusive sets are scored: ``{weakening, stable, strengthening}``
  and ``{bear, neutral, bull}``.  ``P(continuation)``, ``P(reversal)`` and
  ``P(ranging)`` form a third mutually exclusive set, defined only for
  non-neutral origins.
* **Stability** -- the same regression metrics in chronological thirds, so a
  model that only worked in one market phase is visible.

Nothing in this module refits, selects or tunes a model.  Model ranking is a
*reporting* device computed after all forecasts exist; it never feeds back into
an out-of-sample prediction.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .config import TrendSettings
from .ledger import matured_mask
from .targets import DIRECTION_CLASSES, STRENGTH_CLASSES

METRIC_COLUMNS: tuple[str, ...] = (
    "model",
    "horizon_label",
    "horizon_bars",
    "n_matured",
    "mae",
    "rmse",
    "r2",
    "spearman",
    "change_direction_accuracy",
    "change_direction_accuracy_material",
    "category_accuracy",
    "category_macro_f1",
    "category_balanced_accuracy",
    "direction_accuracy",
    "direction_macro_f1",
    "direction_balanced_accuracy",
    "strength_event_accuracy",
    "strength_event_macro_f1",
    "strength_brier",
    "strength_log_loss",
    "strength_ece",
    "direction_brier",
    "direction_log_loss",
    "direction_ece",
    "event_brier",
    "event_log_loss",
    "event_ece",
    "interval_coverage_80",
    "calibration_active_fraction",
)


def _finite_pair(actual: Any, predicted: Any) -> tuple[np.ndarray, np.ndarray]:
    a = pd.to_numeric(pd.Series(actual), errors="coerce").to_numpy(dtype="float64")
    p = pd.to_numeric(pd.Series(predicted), errors="coerce").to_numpy(dtype="float64")
    mask = np.isfinite(a) & np.isfinite(p)
    return a[mask], p[mask]


def r2_score(actual: np.ndarray, predicted: np.ndarray) -> float:
    if actual.size < 2:
        return float("nan")
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    if denominator <= 0:
        return float("nan")
    return float(1.0 - np.sum((actual - predicted) ** 2) / denominator)


def regression_metrics(actual: Any, predicted: Any) -> Dict[str, float]:
    a, p = _finite_pair(actual, predicted)
    if a.size == 0:
        return {
            "n": 0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "spearman": float("nan"),
        }
    mae = float(np.mean(np.abs(a - p)))
    rmse = float(np.sqrt(np.mean((a - p) ** 2)))
    if a.size >= 3 and np.std(a) > 0 and np.std(p) > 0:
        spearman = float(stats.spearmanr(a, p).statistic)
    else:
        spearman = float("nan")
    return {"n": int(a.size), "mae": mae, "rmse": rmse, "r2": r2_score(a, p), "spearman": spearman}


def classification_metrics(
    actual: Any, predicted: Any, labels: Sequence[str]
) -> Dict[str, float]:
    # Reset the index: when ``actual`` is a group of the ledger its index is not
    # 0..n-1, while ``predicted`` is a plain array.  Aligning the two on index
    # would silently score only the few positions that happen to coincide.
    a = pd.Series(actual, dtype="object").reset_index(drop=True)
    p = pd.Series(predicted, dtype="object").reset_index(drop=True)
    mask = a.notna() & p.notna()
    a = a[mask].astype(str).to_numpy()
    p = p[mask].astype(str).to_numpy()
    label_list = [str(x) for x in labels]
    if a.size == 0:
        return {
            "n": 0,
            "accuracy": float("nan"),
            "macro_f1": float("nan"),
            "balanced_accuracy": float("nan"),
        }
    accuracy = float(np.mean(a == p))
    f1s: List[float] = []
    recalls: List[float] = []
    for label in label_list:
        true_positive = float(np.sum((p == label) & (a == label)))
        false_positive = float(np.sum((p == label) & (a != label)))
        false_negative = float(np.sum((p != label) & (a == label)))
        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        f1s.append(float(f1))
        if (true_positive + false_negative) > 0:
            recalls.append(float(recall))
    return {
        "n": int(a.size),
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else float("nan"),
    }


def confusion_frame(
    actual: Any, predicted: Any, labels: Sequence[str]
) -> pd.DataFrame:
    label_list = [str(x) for x in labels]
    a = pd.Series(actual, dtype="object").reset_index(drop=True)
    p = pd.Series(predicted, dtype="object").reset_index(drop=True)
    mask = a.notna() & p.notna()
    table = pd.crosstab(a[mask].astype(str), p[mask].astype(str))
    return table.reindex(index=label_list, columns=label_list, fill_value=0)


def per_class_frame(
    actual: Any, predicted: Any, labels: Sequence[str]
) -> pd.DataFrame:
    label_list = [str(x) for x in labels]
    a = pd.Series(actual, dtype="object").reset_index(drop=True)
    p = pd.Series(predicted, dtype="object").reset_index(drop=True)
    mask = a.notna() & p.notna()
    a = a[mask].astype(str)
    p = p[mask].astype(str)
    rows: List[Dict[str, Any]] = []
    for label in label_list:
        tp = float(np.sum((a == label) & (p == label)))
        fp = float(np.sum((a != label) & (p == label)))
        fn = float(np.sum((a == label) & (p != label)))
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = (
            2 * precision * recall / (precision + recall)
            if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0
            else float("nan")
        )
        rows.append(
            {
                "label": label,
                "support": int(np.sum(a == label)),
                "predicted": int(np.sum(p == label)),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Probability metrics
# --------------------------------------------------------------------------------------
def _probability_matrix(probs: Any, labels: Sequence[str], class_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(probs, dtype="float64")
    if matrix.ndim != 2 or matrix.shape[1] != len(class_names):
        raise ValueError(
            f"probability matrix must have {len(class_names)} columns, got {matrix.shape}"
        )
    mapping = {name: i for i, name in enumerate(class_names)}
    encoded = np.full(len(labels), -1, dtype="int64")
    for i, label in enumerate(pd.Series(labels, dtype="object")):
        if label is not None and str(label) in mapping:
            encoded[i] = mapping[str(label)]
    mask = (encoded >= 0) & np.isfinite(matrix).all(axis=1)
    return matrix[mask], encoded[mask]


def brier_score(probs: Any, labels: Sequence[str], class_names: Sequence[str]) -> float:
    matrix, encoded = _probability_matrix(probs, labels, class_names)
    if encoded.size == 0:
        return float("nan")
    one_hot = np.zeros_like(matrix)
    one_hot[np.arange(len(encoded)), encoded] = 1.0
    return float(np.mean(np.sum((matrix - one_hot) ** 2, axis=1)))


def log_loss(probs: Any, labels: Sequence[str], class_names: Sequence[str]) -> float:
    matrix, encoded = _probability_matrix(probs, labels, class_names)
    if encoded.size == 0:
        return float("nan")
    picked = np.clip(matrix[np.arange(len(encoded)), encoded], 1e-12, 1.0)
    return float(-np.mean(np.log(picked)))


def ece_score(
    probs: Any, labels: Sequence[str], class_names: Sequence[str], n_bins: int = 10
) -> float:
    """Expected calibration error of the predicted class (top-1 confidence)."""
    matrix, encoded = _probability_matrix(probs, labels, class_names)
    if encoded.size == 0:
        return float("nan")
    confidence = matrix.max(axis=1)
    correct = (matrix.argmax(axis=1) == encoded).astype("float64")
    bins = np.clip((confidence * n_bins).astype("int64"), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if not mask.any():
            continue
        total += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(total)


def reliability_frame(
    probs: Any,
    labels: Sequence[str],
    class_names: Sequence[str],
    n_bins: int = 10,
) -> pd.DataFrame:
    """One-vs-rest reliability rows: predicted probability vs observed frequency."""
    matrix, encoded = _probability_matrix(probs, labels, class_names)
    rows: List[Dict[str, Any]] = []
    if encoded.size == 0:
        return pd.DataFrame(columns=["class", "bin", "n", "mean_predicted", "observed"])
    for class_index, name in enumerate(class_names):
        predicted = matrix[:, class_index]
        observed = (encoded == class_index).astype("float64")
        bins = np.clip((predicted * n_bins).astype("int64"), 0, n_bins - 1)
        for b in range(n_bins):
            mask = bins == b
            if not mask.any():
                continue
            rows.append(
                {
                    "class": name,
                    "bin": b,
                    "bin_low": b / n_bins,
                    "bin_high": (b + 1) / n_bins,
                    "n": int(mask.sum()),
                    "mean_predicted": float(predicted[mask].mean()),
                    "observed": float(observed[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def probability_metrics(
    probs: Any,
    labels: Sequence[str],
    class_names: Sequence[str],
    n_bins: int = 10,
) -> Dict[str, float]:
    return {
        "brier": brier_score(probs, labels, class_names),
        "log_loss": log_loss(probs, labels, class_names),
        "ece": ece_score(probs, labels, class_names, n_bins),
    }


# --------------------------------------------------------------------------------------
# Block bootstrap
# --------------------------------------------------------------------------------------
def block_bootstrap_indices(
    n: int, block_rows: int, reps: int, seed: int
) -> Iterable[np.ndarray]:
    """Contiguous blocks of row positions, sampled with replacement.

    Blocks preserve local dependence (overlapping forecast windows), which an
    i.i.d. bootstrap would destroy.
    """
    rng = np.random.default_rng(int(seed))
    block = max(1, int(block_rows))
    n_blocks = max(1, int(math.ceil(n / block)))
    for _ in range(int(reps)):
        starts = rng.integers(0, max(1, n), size=n_blocks)
        indices = np.concatenate(
            [np.arange(start, min(start + block, n)) for start in starts]
        )
        yield indices[:n]


def bootstrap_ci(
    values: np.ndarray,
    *,
    statistic: str = "mean",
    reps: int = 500,
    block_rows: int = 24,
    seed: int = 42,
    level: float = 0.95,
) -> Dict[str, float]:
    values = np.asarray(values, dtype="float64")
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"estimate": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    if statistic == "mean":
        estimate = float(finite.mean())
        reducer = np.mean
    elif statistic == "share_positive":
        estimate = float(np.mean(finite > 0))
        reducer = lambda x: float(np.mean(x > 0))  # noqa: E731
    else:
        raise ValueError(f"unknown bootstrap statistic {statistic!r}")
    if reps <= 0 or finite.size < 3:
        return {"estimate": estimate, "low": float("nan"), "high": float("nan"), "n": int(finite.size)}
    samples: List[float] = []
    for indices in block_bootstrap_indices(finite.size, block_rows, reps, seed):
        draw = finite[indices]
        if draw.size:
            samples.append(float(reducer(draw)))
    if not samples:
        return {"estimate": estimate, "low": float("nan"), "high": float("nan"), "n": int(finite.size)}
    alpha = (1.0 - level) / 2.0
    return {
        "estimate": estimate,
        "low": float(np.quantile(samples, alpha)),
        "high": float(np.quantile(samples, 1.0 - alpha)),
        "n": int(finite.size),
    }


def paired_bootstrap_difference(
    a: np.ndarray,
    b: np.ndarray,
    *,
    metric: str = "mae",
    reps: int = 500,
    block_rows: int = 24,
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap ``metric(a) - metric(b)`` on aligned rows (negative = A better)."""
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if a.size < 3:
        return {
            "difference": float("nan"),
            "low": float("nan"),
            "high": float("nan"),
            "n": int(a.size),
            "share_a_better": float("nan"),
        }

    if metric == "mae":
        reducer = lambda x, y: float(np.mean(np.abs(x)) - np.mean(np.abs(y)))  # noqa: E731
    elif metric == "squared":
        reducer = lambda x, y: float(np.mean(x ** 2) - np.mean(y ** 2))  # noqa: E731
    else:
        raise ValueError(f"unknown paired metric {metric!r}")

    observed = reducer(a, b)
    if reps <= 0:
        return {
            "difference": observed,
            "low": float("nan"),
            "high": float("nan"),
            "n": int(a.size),
            "share_a_better": float("nan"),
        }
    samples: List[float] = []
    for indices in block_bootstrap_indices(a.size, block_rows, reps, seed):
        samples.append(reducer(a[indices], b[indices]))
    samples_array = np.asarray(samples, dtype="float64")
    return {
        "difference": observed,
        "low": float(np.quantile(samples_array, 0.025)),
        "high": float(np.quantile(samples_array, 0.975)),
        "n": int(a.size),
        "share_a_better": float(np.mean(samples_array < 0)),
    }


# --------------------------------------------------------------------------------------
# Row-level scoring and the main evaluation table
# --------------------------------------------------------------------------------------
def attach_row_scores(frame: pd.DataFrame, settings: TrendSettings) -> pd.DataFrame:
    """Add per-row errors used by the metrics and by the reliability diagrams."""
    out = frame.copy()
    material = float(settings.targets["material_change_threshold"])
    actual_delta = pd.to_numeric(out.get("actual_delta_score"), errors="coerce")
    predicted_delta = pd.to_numeric(out.get("expected_delta_score"), errors="coerce")
    sign_match = np.sign(actual_delta) == np.sign(predicted_delta)
    out["direction_change_correct"] = sign_match.where(
        actual_delta.notna() & predicted_delta.notna() & (actual_delta != 0)
    )
    out["direction_change_correct_material"] = sign_match.where(
        actual_delta.notna() & predicted_delta.notna() & (actual_delta.abs() >= material)
    )
    residual = pd.to_numeric(out["actual_score"], errors="coerce") - pd.to_numeric(
        out["predicted_score"], errors="coerce"
    )
    out["abs_error"] = residual.abs()
    out["sq_error"] = residual ** 2
    return out


def _metric_row(frame: pd.DataFrame, settings: TrendSettings) -> Dict[str, Any]:
    regression = regression_metrics(frame["actual_score"], frame["predicted_score"])
    category = classification_metrics(
        frame["actual_category"], frame["predicted_category"], settings.categories
    )
    direction = classification_metrics(
        frame["actual_direction"], frame["predicted_direction"], DIRECTION_CLASSES
    )
    strength_event_actual = frame.get("actual_strength_event")
    predicted_event = np.asarray(
        [STRENGTH_CLASSES[int(np.argmax(row))] for row in frame[["prob_weakening", "prob_stable", "prob_strengthening"]].to_numpy(dtype="float64")]
    )
    strength_event = classification_metrics(strength_event_actual, predicted_event, STRENGTH_CLASSES)

    strength_probs = frame[["prob_weakening", "prob_stable", "prob_strengthening"]].to_numpy(dtype="float64")
    direction_probs = frame[["prob_bear", "prob_neutral", "prob_bull"]].to_numpy(dtype="float64")
    event_probs = frame[["prob_continuation", "prob_reversal", "prob_ranging"]].to_numpy(dtype="float64")
    event_actual = np.where(
        pd.to_numeric(frame["actual_continuation"], errors="coerce").fillna(0) >= 0.5,
        "continuation",
        np.where(
            pd.to_numeric(frame["actual_reversal"], errors="coerce").fillna(0) >= 0.5,
            "reversal",
            np.where(
                pd.to_numeric(frame["actual_ranging"], errors="coerce").fillna(0) >= 0.5,
                "ranging",
                None,
            ),
        ),
    )
    strength_prob = probability_metrics(
        strength_probs,
        frame.get("actual_strength_event"),
        STRENGTH_CLASSES,
        int(settings.evaluation["reliability_bins"]),
    )
    direction_prob = probability_metrics(
        direction_probs,
        frame.get("actual_direction"),
        DIRECTION_CLASSES,
        int(settings.evaluation["reliability_bins"]),
    )
    event_prob = probability_metrics(
        event_probs,
        event_actual,
        ("continuation", "reversal", "ranging"),
        int(settings.evaluation["reliability_bins"]),
    )

    change_direction = pd.to_numeric(
        frame.get("direction_change_correct"), errors="coerce"
    ).dropna()
    change_direction_material = pd.to_numeric(
        frame.get("direction_change_correct_material"), errors="coerce"
    ).dropna()
    interval_low = pd.to_numeric(frame.get("interval_low"), errors="coerce")
    interval_high = pd.to_numeric(frame.get("interval_high"), errors="coerce")
    actual = pd.to_numeric(frame.get("actual_score"), errors="coerce")
    inside = ((actual >= interval_low) & (actual <= interval_high)).where(
        actual.notna() & interval_low.notna() & interval_high.notna()
    )
    return {
        "model": str(frame["model"].iloc[0]),
        "horizon_label": str(frame["horizon_label"].iloc[0]),
        "horizon_bars": int(frame["horizon_bars"].iloc[0]),
        "n_matured": int(len(frame)),
        "mae": regression["mae"],
        "rmse": regression["rmse"],
        "r2": regression["r2"],
        "spearman": regression["spearman"],
        "change_direction_accuracy": float(change_direction.mean()) if len(change_direction) else float("nan"),
        "change_direction_accuracy_material": float(change_direction_material.mean()) if len(change_direction_material) else float("nan"),
        "category_accuracy": category["accuracy"],
        "category_macro_f1": category["macro_f1"],
        "category_balanced_accuracy": category["balanced_accuracy"],
        "direction_accuracy": direction["accuracy"],
        "direction_macro_f1": direction["macro_f1"],
        "direction_balanced_accuracy": direction["balanced_accuracy"],
        "strength_event_accuracy": strength_event["accuracy"],
        "strength_event_macro_f1": strength_event["macro_f1"],
        "strength_brier": strength_prob["brier"],
        "strength_log_loss": strength_prob["log_loss"],
        "strength_ece": strength_prob["ece"],
        "direction_brier": direction_prob["brier"],
        "direction_log_loss": direction_prob["log_loss"],
        "direction_ece": direction_prob["ece"],
        "event_brier": event_prob["brier"],
        "event_log_loss": event_prob["log_loss"],
        "event_ece": event_prob["ece"],
        "interval_coverage_80": float(inside.mean()) if inside.notna().any() else float("nan"),
        "calibration_active_fraction": float(
            pd.to_numeric(frame.get("calibration_active"), errors="coerce").fillna(0).mean()
        ),
    }


def evaluate_by_model_horizon(
    joined: pd.DataFrame, settings: TrendSettings
) -> pd.DataFrame:
    if joined.empty:
        return pd.DataFrame(columns=list(METRIC_COLUMNS))
    data = joined.loc[matured_mask(joined)].copy()
    data = attach_row_scores(data, settings)
    rows: List[Dict[str, Any]] = []
    for (model, label), group in data.groupby(["model", "horizon_label"], sort=False):
        group = group.sort_values("timestamp")
        if len(group) == 0:
            continue
        rows.append(_metric_row(group, settings))
    return pd.DataFrame(rows, columns=list(METRIC_COLUMNS))


def evaluate_by_period(
    joined: pd.DataFrame, settings: TrendSettings
) -> pd.DataFrame:
    if joined.empty:
        return pd.DataFrame(columns=["model", "horizon_label", "period", "start", "end", "n", "mae", "rmse", "r2", "direction_accuracy"])
    data = joined.loc[matured_mask(joined)].copy()
    rows: List[Dict[str, Any]] = []
    bins = max(2, int(settings.evaluation["period_bins"]))
    for (model, label), group in data.groupby(["model", "horizon_label"], sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        if group.empty:
            continue
        edges = np.linspace(0, len(group), bins + 1, dtype=int)
        for period in range(bins):
            chunk = group.iloc[edges[period] : edges[period + 1]]
            if chunk.empty:
                continue
            regression = regression_metrics(chunk["actual_score"], chunk["predicted_score"])
            direction = classification_metrics(
                chunk["actual_direction"], chunk["predicted_direction"], DIRECTION_CLASSES
            )
            rows.append(
                {
                    "model": model,
                    "horizon_label": label,
                    "period": period + 1,
                    "start": chunk["timestamp"].iloc[0],
                    "end": chunk["timestamp"].iloc[-1],
                    "n": int(len(chunk)),
                    "mae": regression["mae"],
                    "rmse": regression["rmse"],
                    "r2": regression["r2"],
                    "direction_accuracy": direction["accuracy"],
                }
            )
    return pd.DataFrame(rows)


def reliability_table(
    joined: pd.DataFrame, settings: TrendSettings
) -> pd.DataFrame:
    """Reliability rows for every model/horizon and probability set."""
    if joined.empty:
        return pd.DataFrame(
            columns=["model", "horizon_label", "probability_set", "class", "bin", "n", "mean_predicted", "observed"]
        )
    data = joined.loc[matured_mask(joined)]
    bins = int(settings.evaluation["reliability_bins"])
    rows: List[pd.DataFrame] = []
    for (model, label), group in data.groupby(["model", "horizon_label"], sort=False):
        strength = reliability_frame(
            group[["prob_weakening", "prob_stable", "prob_strengthening"]].to_numpy(dtype="float64"),
            group.get("actual_strength_event"),
            STRENGTH_CLASSES,
            bins,
        )
        direction = reliability_frame(
            group[["prob_bear", "prob_neutral", "prob_bull"]].to_numpy(dtype="float64"),
            group.get("actual_direction"),
            DIRECTION_CLASSES,
            bins,
        )
        for name, frame in (("strength", strength), ("direction", direction)):
            if frame.empty:
                continue
            frame = frame.copy()
            frame.insert(0, "horizon_label", label)
            frame.insert(0, "model", model)
            frame.insert(2, "probability_set", name)
            rows.append(frame)
    if not rows:
        return pd.DataFrame(
            columns=["model", "horizon_label", "probability_set", "class", "bin", "n", "mean_predicted", "observed"]
        )
    return pd.concat(rows, ignore_index=True)


def confusion_tables(
    joined: pd.DataFrame, settings: TrendSettings
) -> Dict[str, pd.DataFrame]:
    """Confusion matrices for category, direction and strength event."""
    if joined.empty:
        return {
            "category": confusion_frame([], [], settings.categories),
            "direction": confusion_frame([], [], DIRECTION_CLASSES),
            "strength_event": confusion_frame([], [], STRENGTH_CLASSES),
        }
    predicted_event = np.asarray(
        [STRENGTH_CLASSES[int(np.argmax(row))] for row in joined[["prob_weakening", "prob_stable", "prob_strengthening"]].to_numpy(dtype="float64")]
    )
    return {
        "category": confusion_frame(joined["actual_category"], joined["predicted_category"], settings.categories),
        "direction": confusion_frame(joined["actual_direction"], joined["predicted_direction"], DIRECTION_CLASSES),
        "strength_event": confusion_frame(joined["actual_strength_event"], predicted_event, STRENGTH_CLASSES),
    }


def per_class_tables(
    joined: pd.DataFrame, settings: TrendSettings
) -> pd.DataFrame:
    if joined.empty:
        return pd.DataFrame(columns=["task", "label", "support", "predicted", "precision", "recall", "f1"])
    predicted_event = np.asarray(
        [STRENGTH_CLASSES[int(np.argmax(row))] for row in joined[["prob_weakening", "prob_stable", "prob_strengthening"]].to_numpy(dtype="float64")]
    )
    rows: List[pd.DataFrame] = []
    for task, actual, predicted, labels in (
        ("category", joined["actual_category"], joined["predicted_category"], settings.categories),
        ("direction", joined["actual_direction"], joined["predicted_direction"], DIRECTION_CLASSES),
        ("strength_event", joined["actual_strength_event"], predicted_event, STRENGTH_CLASSES),
    ):
        frame = per_class_frame(actual, predicted, labels)
        frame.insert(0, "task", task)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def rank_models(
    metrics: pd.DataFrame, settings: TrendSettings, *, metric: str = "mae"
) -> pd.DataFrame:
    """Best model per horizon by an out-of-sample metric (reporting only)."""
    if metrics.empty:
        return pd.DataFrame(columns=["horizon_label", "horizon_bars", "model", "mae", "rmse", "r2", "n_matured"])
    eligible = metrics.loc[
        pd.to_numeric(metrics["n_matured"], errors="coerce")
        >= int(settings.evaluation["min_samples"])
    ].copy()
    rows: List[Dict[str, Any]] = []
    for label, group in eligible.groupby("horizon_label", sort=False):
        ordered = group.sort_values([metric, "r2"], ascending=[True, False], na_position="last")
        best = ordered.iloc[0]
        rows.append(
            {
                "horizon_label": label,
                "horizon_bars": int(best["horizon_bars"]),
                "model": best["model"],
                "mae": float(best["mae"]),
                "rmse": float(best["rmse"]),
                "r2": float(best["r2"]),
                "n_matured": int(best["n_matured"]),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "horizon_label",
                "horizon_bars",
                "model",
                "mae",
                "rmse",
                "r2",
                "n_matured",
            ]
        )
    return pd.DataFrame(rows).sort_values("horizon_bars").reset_index(drop=True)


def compare_models_paired(
    joined: pd.DataFrame,
    settings: TrendSettings,
    *,
    model_a: str,
    model_b: str,
) -> pd.DataFrame:
    """Paired block-bootstrap comparison of A against B on aligned origins.

    Lower MAE / Brier is better, so a negative difference favours A.  The
    bootstrap interval describes sampling uncertainty; it is not a p-value and
    the text never claims statistical significance.
    """
    if joined.empty:
        return pd.DataFrame()
    data = joined.loc[matured_mask(joined)]
    rows: List[Dict[str, Any]] = []
    reps = int(settings.evaluation["bootstrap_reps"])
    block = max(1, int(settings.evaluation["bootstrap_block_bars"]))
    seed = int(settings.evaluation["seed"])
    for label in sorted(data["horizon_label"].unique()):
        left = data.loc[(data["model"] == model_a) & (data["horizon_label"] == label)]
        right = data.loc[(data["model"] == model_b) & (data["horizon_label"] == label)]
        if left.empty or right.empty:
            continue
        merged = left.merge(
            right, on=["timestamp", "horizon_bars"], suffixes=("_a", "_b")
        )
        if merged.empty:
            continue
        residual_a = (
            pd.to_numeric(merged["actual_score_a"], errors="coerce")
            - pd.to_numeric(merged["predicted_score_a"], errors="coerce")
        ).to_numpy(dtype="float64")
        residual_b = (
            pd.to_numeric(merged["actual_score_b"], errors="coerce")
            - pd.to_numeric(merged["predicted_score_b"], errors="coerce")
        ).to_numpy(dtype="float64")
        score_comparison = paired_bootstrap_difference(
            residual_a, residual_b, metric="mae", reps=reps, block_rows=block, seed=seed
        )
        rows.append(
            {
                "horizon_label": label,
                "model_a": model_a,
                "model_b": model_b,
                "metric": "mae_score",
                "difference_a_minus_b": score_comparison["difference"],
                "ci_low": score_comparison["low"],
                "ci_high": score_comparison["high"],
                "n": score_comparison["n"],
                "share_a_better": score_comparison["share_a_better"],
            }
        )
        brier_comparison = paired_bootstrap_difference(
            _row_brier(
                merged[["prob_weakening_a", "prob_stable_a", "prob_strengthening_a"]].to_numpy(dtype="float64"),
                merged["actual_strength_event_a"],
                STRENGTH_CLASSES,
            ),
            _row_brier(
                merged[["prob_weakening_b", "prob_stable_b", "prob_strengthening_b"]].to_numpy(dtype="float64"),
                merged["actual_strength_event_b"],
                STRENGTH_CLASSES,
            ),
            metric="mae",
            reps=reps,
            block_rows=block,
            seed=seed,
        )
        rows.append(
            {
                "horizon_label": label,
                "model_a": model_a,
                "model_b": model_b,
                "metric": "brier_strength",
                "difference_a_minus_b": brier_comparison["difference"],
                "ci_low": brier_comparison["low"],
                "ci_high": brier_comparison["high"],
                "n": brier_comparison["n"],
                "share_a_better": brier_comparison["share_a_better"],
            }
        )
    return pd.DataFrame(rows)


def _row_brier(
    probs: np.ndarray, labels: Sequence[str], class_names: Sequence[str]
) -> np.ndarray:
    mapping = {name: i for i, name in enumerate(class_names)}
    encoded = np.asarray(
        [mapping.get(str(v), -1) if v is not None else -1 for v in labels], dtype="int64"
    )
    one_hot = np.zeros_like(probs)
    valid = encoded >= 0
    one_hot[np.arange(len(encoded))[valid], encoded[valid]] = 1.0
    out = np.sum((probs - one_hot) ** 2, axis=1)
    out[~valid] = np.nan
    return out


def evaluate_run(
    joined: pd.DataFrame, settings: TrendSettings
) -> Dict[str, pd.DataFrame]:
    """Every evaluation table the page and the artefacts need."""
    metrics = evaluate_by_model_horizon(joined, settings)
    periods = evaluate_by_period(joined, settings)
    reliability = reliability_table(joined, settings)
    confusion = confusion_tables(joined, settings)
    per_class = per_class_tables(joined, settings)
    ranking = rank_models(metrics, settings)
    return {
        "metrics": metrics,
        "by_period": periods,
        "calibration": reliability,
        "ranking": ranking,
        "per_class": per_class,
        "confusion_category": confusion["category"],
        "confusion_direction": confusion["direction"],
        "confusion_strength_event": confusion["strength_event"],
    }
