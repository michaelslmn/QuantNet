"""Timeline analysis layer: presets, event tables, comparison, summary, artifacts.

This module is deliberately *pure* (pandas/numpy in, pandas/dict out, no Streamlit, no
clock): every timestamp it produces or stamps into a filename comes from the candle index
the caller supplies, never from ``datetime.now()``. That makes results reproducible —
re-running the workspace over the same candles with the same settings yields byte-identical
artifacts — and it is asserted in ``tests/test_change_detection.py``.

CUSUM presets
-------------
Three named presets fix the strict-vs-sensitive judgement so it is reviewable instead of
living in someone's slider positions (values from the Timeline workspace spec):

============  ====  ======  =========  ============
preset        k     h       cooldown   reset_factor
============  ====  ======  =========  ============
STRICT        1.25  5.0     12         0.0
MEDIUM        0.75  4.0     6          0.5
SENSITIVE     0.50  3.0     4          0.5
============  ====  ======  ============

``CUSTOM`` is not a preset: it means "the session's own slider values", and
:func:`resolve_cusum_preset` returns those values untouched.

Event comparison
----------------
:class:`LABEL_CONFIRMED_BY_BOTH` etc. partition *events* (one row per debounced detection
from either detector) as follows:

* ``CONFIRMED_BY_BOTH`` — a CUSUM and a BOCPD event paired within the matching window
  (default 8 bars = 2 h at 15 m) with a corroborated direction.
* ``NEAR_MATCH`` — paired within the window, but no direction could be corroborated: the
  two detectors found *a* change close together while its sign stayed unassigned.
* ``CUSUM_ONLY`` / ``BOCPD_ONLY`` — an event with no partner inside the window.
* ``NO_MATCH`` — a *bar* label, emitted by :func:`classify_timeline` for scored bars that
  are not the site of any event, so every bar in a window carries exactly one of the five
  labels and the counts sum to the number of bars.

Marker shapes (chart legend, shared with the Timeline page): CUSUM = triangle,
BOCPD = circle, HMM transition = star — :data:`MARKER_SHAPES`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

LABEL_CONFIRMED_BY_BOTH = "CONFIRMED_BY_BOTH"
LABEL_CUSUM_ONLY = "CUSUM_ONLY"
LABEL_BOCPD_ONLY = "BOCPD_ONLY"
LABEL_NEAR_MATCH = "NEAR_MATCH"
LABEL_NO_MATCH = "NO_MATCH"

CLASSIFICATION_LABELS = (
    LABEL_CONFIRMED_BY_BOTH,
    LABEL_CUSUM_ONLY,
    LABEL_BOCPD_ONLY,
    LABEL_NEAR_MATCH,
    LABEL_NO_MATCH,
)

#: Marker shapes for the Timeline chart. Fixed by the workspace spec so a reader can
#: recognise a detector by shape alone, independent of colour.
MARKER_SHAPES = {"CUSUM": "triangle", "BOCPD": "circle", "HMM": "star"}

#: Named CUSUM presets, in the strictness order the UI lists them.
CUSUM_PRESETS: Dict[str, Dict[str, float]] = {
    "STRICT": {"k": 1.25, "h": 5.0, "cooldown_bars": 12, "reset_factor": 0.0},
    "MEDIUM": {"k": 0.75, "h": 4.0, "cooldown_bars": 6, "reset_factor": 0.5},
    "SENSITIVE": {"k": 0.50, "h": 3.0, "cooldown_bars": 4, "reset_factor": 0.5},
}

#: Default CUSUM/BOCPD matching window: 8 bars of 15 minutes = 2 hours.
DEFAULT_MATCHING_WINDOW_BARS = 8


def resolve_cusum_preset(name: str, session_values: Mapping[str, float]) -> Dict[str, float]:
    """Return the effective CUSUM settings for preset ``name``.

    ``CUSTOM`` (and any unknown name) returns ``session_values`` unchanged — the session's
    slider values *are* the configuration — while a named preset returns exactly its fixed
    values regardless of the sliders, so "STRICT" always means the same detector.
    """
    key = str(name).upper()
    if key in CUSUM_PRESETS:
        return dict(CUSUM_PRESETS[key])
    if key != "CUSTOM":
        raise KeyError(
            f"unknown CUSUM preset {name!r}; expected one of "
            f"{sorted(CUSUM_PRESETS)} or 'CUSTOM'"
        )
    missing = {"k", "h", "cooldown_bars", "reset_factor"} - set(session_values)
    if missing:
        raise ValueError(f"CUSTOM preset needs session values for {sorted(missing)}")
    return {k: float(session_values[k]) for k in ("k", "h", "cooldown_bars", "reset_factor")}


def extract_events(
    online: pd.DataFrame,
    *,
    detector: str,
    warmup_bars: int = 0,
    min_separation_bars: int = 12,
    score_column: Optional[str] = None,
) -> pd.DataFrame:
    """Collapse one detector's per-bar alarms into one row per event.

    Debounced like :meth:`ChangeDetectionEngine.events`: alarms closer together than
    ``min_separation_bars`` are one event, keeping the *first* and its strongest reading,
    so a single real shift is not reported as a burst.

    Parameters
    ----------
    online:
        The engine's ``online`` frame (causal columns only).
    detector:
        ``"cusum"`` or ``"bocpd"``.
    score_column:
        Reading kept per event; defaults to that detector's change score.

    Returns
    -------
    DataFrame with columns ``timestamp``, ``bar_index``, ``detector``, ``score``,
    ``direction``; empty-but-typed when nothing fired.
    """
    if detector not in ("cusum", "bocpd"):
        raise ValueError(f"detector must be 'cusum' or 'bocpd', got {detector!r}")
    flag_col = f"{detector}_detected"
    if flag_col not in online.columns:
        raise KeyError(f"frame is missing {flag_col!r}")
    if score_column is None:
        score_column = (
            "cusum_change_score" if detector == "cusum" else "bocpd_change_probability"
        )
    direction_col = "change_direction" if "change_direction" in online.columns else None

    flags = online[flag_col].to_numpy(dtype=bool)
    scores = (
        online[score_column].to_numpy(dtype=float)
        if score_column in online.columns
        else np.full(len(online), np.nan)
    )
    directions = (
        online[direction_col].to_numpy()
        if direction_col
        else np.full(len(online), "none", dtype=object)
    )

    rows: list[Dict[str, Any]] = []
    last_kept = -10**9
    for pos in np.flatnonzero(flags):
        pos = int(pos)
        if pos < int(warmup_bars):
            continue
        if min_separation_bars > 0 and pos - last_kept < min_separation_bars:
            # Keep the first event but track its strongest reading, as the engine does.
            if rows and np.isfinite(scores[pos]) and (
                not np.isfinite(rows[-1]["score"]) or scores[pos] > rows[-1]["score"]
            ):
                rows[-1]["score"] = float(scores[pos])
            continue
        last_kept = pos
        rows.append(
            {
                "timestamp": online.index[pos],
                "bar_index": pos,
                "detector": detector.upper(),
                "score": float(scores[pos]) if np.isfinite(scores[pos]) else np.nan,
                "direction": str(directions[pos]),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["timestamp", "bar_index", "detector", "score", "direction"],
    )


def match_events(
    cusum_events: pd.DataFrame,
    bocpd_events: pd.DataFrame,
    *,
    window_bars: int = DEFAULT_MATCHING_WINDOW_BARS,
    require_direction_agreement: bool = True,
) -> pd.DataFrame:
    """Pair the two detectors' events and classify each one.

    Pairing is symmetric and nearest-neighbour (the same rule as the engine's
    ``_agreeing_pairs``): BOCPD tends to lead CUSUM by a few bars, so matching only
    "CUSUM then BOCPD" would discard every real detection. Each event pairs at most once.

    The anchor of a pair is the *earlier* of the two alarms — the bar a live system would
    have flagged first — and ``lag_bars`` is the absolute distance between them.
    """
    if window_bars < 0:
        raise ValueError(f"window_bars must be >= 0, got {window_bars}")
    cus = cusum_events.reset_index(drop=True)
    boc = bocpd_events.reset_index(drop=True)
    cus_pos = cus["bar_index"].to_numpy(dtype=int) if len(cus) else np.array([], dtype=int)
    boc_pos = boc["bar_index"].to_numpy(dtype=int) if len(boc) else np.array([], dtype=int)

    pair_of_cusum: Dict[int, int] = {}
    used: set = set()
    boc_by_pos = {int(p): j for j, p in enumerate(boc_pos)}
    for i, pos in enumerate(cus_pos):
        candidates = [int(p) for p in boc_pos if abs(int(p) - int(pos)) <= window_bars]
        fresh = sorted(p for p in candidates if p not in used)
        if not fresh:
            continue
        pick = min(fresh, key=lambda p: (abs(p - int(pos)), p))
        used.add(pick)
        pair_of_cusum[i] = boc_by_pos[pick]

    rows: list[Dict[str, Any]] = []
    paired_bocpd = set(pair_of_cusum.values())
    for i, cu in cus.iterrows():
        j = pair_of_cusum.get(int(i))
        if j is None:
            rows.append(
                {
                    "anchor": cu["timestamp"],
                    "cusum_timestamp": cu["timestamp"],
                    "bocpd_timestamp": pd.NaT,
                    "lag_bars": np.nan,
                    "classification": LABEL_CUSUM_ONLY,
                    "direction": str(cu.get("direction", "none")),
                    "cusum_score": float(cu.get("score", np.nan)),
                    "bocpd_probability": np.nan,
                }
            )
            continue
        bo = boc.iloc[j]
        lag = abs(int(bo["bar_index"]) - int(cu["bar_index"]))
        direction = str(cu.get("direction", "none"))
        confirmed = (not require_direction_agreement) or direction in ("positive", "negative")
        anchor = cu["timestamp"] if cu["bar_index"] <= bo["bar_index"] else bo["timestamp"]
        rows.append(
            {
                "anchor": anchor,
                "cusum_timestamp": cu["timestamp"],
                "bocpd_timestamp": bo["timestamp"],
                "lag_bars": lag,
                "classification": (
                    LABEL_CONFIRMED_BY_BOTH if confirmed else LABEL_NEAR_MATCH
                ),
                "direction": direction,
                "cusum_score": float(cu.get("score", np.nan)),
                "bocpd_probability": float(bo.get("score", np.nan)),
            }
        )
    for j, bo in boc.iterrows():
        if int(j) in paired_bocpd:
            continue
        rows.append(
            {
                "anchor": bo["timestamp"],
                "cusum_timestamp": pd.NaT,
                "bocpd_timestamp": bo["timestamp"],
                "lag_bars": np.nan,
                "classification": LABEL_BOCPD_ONLY,
                "direction": "none",
                "cusum_score": np.nan,
                "bocpd_probability": float(bo.get("score", np.nan)),
            }
        )

    out = pd.DataFrame(
        rows,
        columns=[
            "anchor",
            "cusum_timestamp",
            "bocpd_timestamp",
            "lag_bars",
            "classification",
            "direction",
            "cusum_score",
            "bocpd_probability",
        ],
    )
    if out.empty:
        return out
    return out.sort_values("anchor", kind="stable").reset_index(drop=True)


def summary_cards(
    cusum_events: pd.DataFrame,
    bocpd_events: pd.DataFrame,
    comparison: pd.DataFrame,
) -> Dict[str, Any]:
    """The eight summary cards the Timeline workspace shows.

    ``agreement_rate`` is ``confirmed / max(n_cusum, n_bocpd)`` (0.0 when neither fired —
    agreement about *nothing* is not 100% agreement) and ``median_detection_diff_bars`` is
    the median absolute lag over paired events.
    """
    n_cusum = int(len(cusum_events))
    n_bocpd = int(len(bocpd_events))
    if len(comparison):
        classes = comparison["classification"]
        n_confirmed = int((classes == LABEL_CONFIRMED_BY_BOTH).sum())
        n_near = int((classes == LABEL_NEAR_MATCH).sum())
        n_cusum_only = int((classes == LABEL_CUSUM_ONLY).sum())
        n_bocpd_only = int((classes == LABEL_BOCPD_ONLY).sum())
        paired_lags = pd.to_numeric(
            comparison.loc[comparison["bocpd_timestamp"].notna(), "lag_bars"],
            errors="coerce",
        ).dropna()
        median_diff = float(paired_lags.median()) if len(paired_lags) else np.nan
        max_diff = float(paired_lags.max()) if len(paired_lags) else np.nan
    else:
        n_confirmed = n_near = n_cusum_only = n_bocpd_only = 0
        median_diff = max_diff = np.nan
    denominator = max(n_cusum, n_bocpd)
    return {
        "cusum_events": n_cusum,
        "bocpd_events": n_bocpd,
        "confirmed_by_both": n_confirmed,
        "near_match": n_near,
        "cusum_only": n_cusum_only,
        "bocpd_only": n_bocpd_only,
        "agreement_rate": float(n_confirmed / denominator) if denominator else 0.0,
        "median_detection_diff_bars": median_diff,
        "max_detection_diff_bars": max_diff,
    }


def classify_timeline(
    index: pd.Index,
    comparison: pd.DataFrame,
    *,
    event_bars: Optional[Mapping[str, Sequence[int]]] = None,
) -> pd.Series:
    """One label per bar, so all five classifications cover a window exhaustively.

    Anchor bars of paired events take the pair's classification; bars of unpaired events
    (``event_bars`` as ``{"CUSUM": [...], "BOCPD": [...]}`` bar indices) take
    ``CUSUM_ONLY``/``BOCPD_ONLY``; every other scored bar is ``NO_MATCH``.
    """
    labels = pd.Series(LABEL_NO_MATCH, index=index, dtype="object")
    if len(comparison):
        anchors = pd.to_datetime(comparison["anchor"], errors="coerce")
        valid = anchors.notna()
        for anchor, cls in zip(anchors[valid], comparison.loc[valid, "classification"]):
            if anchor in labels.index:
                labels.loc[anchor] = cls
    for detector, bars in (event_bars or {}).items():
        col = LABEL_CUSUM_ONLY if str(detector).upper() == "CUSUM" else LABEL_BOCPD_ONLY
        for b in bars:
            b = int(b)
            if 0 <= b < len(labels) and labels.iloc[b] == LABEL_NO_MATCH:
                labels.iloc[b] = col
    return labels.rename("classification")


def artifact_dir_name(anchor: pd.Timestamp) -> str:
    """Directory name for one workspace save: ``timeline_change_detection_<candle time>``.

    The stamp is the *candle* timestamp (UTC, from the data index), never the wall clock —
    a save is a property of the data it describes, so re-running on the same candles lands
    in the same directory instead of scattering identical results across today's and
    tomorrow's clock.
    """
    ts = pd.Timestamp(anchor)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC")
    else:
        ts = ts.tz_localize("UTC")
    return f"timeline_change_detection_{ts.strftime('%Y%m%d_%H%M%S')}"


def write_timeline_artifacts(
    base_dir: Path | str,
    *,
    anchor: pd.Timestamp,
    config: Mapping[str, Any],
    cusum_events: pd.DataFrame,
    bocpd_events: pd.DataFrame,
    comparison: pd.DataFrame,
    summary: Mapping[str, Any],
    pelt_events: pd.DataFrame | None = None,
) -> Path:
    """Write the artifact files of one workspace save and return the directory.

    ``config`` is the *effective session* configuration (preset, thresholds, matching
    window, input, data label). It is written only into the new directory as
    ``config.json``; nothing here ever writes back to ``config/default.yaml`` or any other
    source file — session overrides stay session overrides. Assertions in
    ``tests/test_change_detection.py`` pin both behaviours.

    Files: ``config.json``, ``cusum_events.csv``, ``bocpd_events.csv``,
    ``comparison.csv``, ``summary.json``, and ``pelt_events.csv`` when ``pelt_events``
    is provided.
    """
    target = Path(base_dir) / artifact_dir_name(anchor)
    target.mkdir(parents=True, exist_ok=True)

    def _jsonable(value: Any) -> Any:
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating, float)):
            # NaN/inf are not valid JSON; they arrive as "no paired lag" etc.
            return float(value) if np.isfinite(value) else None
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if isinstance(value, dict):
            return {str(k): _jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonable(v) for v in value]
        return value

    (target / "config.json").write_text(
        json.dumps(_jsonable(dict(config)), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (target / "summary.json").write_text(
        json.dumps(_jsonable(dict(summary)), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    cusum_events.to_csv(target / "cusum_events.csv", index=False)
    bocpd_events.to_csv(target / "bocpd_events.csv", index=False)
    comparison.to_csv(target / "comparison.csv", index=False)
    if pelt_events is not None and len(pelt_events):
        pelt_events.to_csv(target / "pelt_events.csv", index=False)
    return target
