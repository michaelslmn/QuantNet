"""Tests for the pre-flight walk-forward cost projection.

The default schedule in ``config/default.yaml`` (daily refits, no fold cap) is
faithful to the brief and, on a multi-year 15m series, is a multi-day job. The
only thing standing between the user and a wasted week is a warning printed
*before* the loop starts, so that arithmetic is worth pinning down.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

import train as T
from src.config import load_config


@pytest.fixture
def say():
    lines: list[str] = []

    def _say(*parts):
        lines.append(" ".join(str(p) for p in parts))

    _say.lines = lines  # type: ignore[attr-defined]
    return _say


def _projection(say, n_rows: int = 246_000, **overrides):
    cfg = load_config()
    for key, value in overrides.items():
        cfg.set(key, value)
    T._warn_if_walk_forward_is_enormous(cfg, pd.DataFrame(index=range(n_rows)), 4, say)
    text = "\n".join(say.lines)
    oos = next((ln for ln in say.lines if "out-of-sample bars" in ln), "")
    refits = next((ln for ln in say.lines if "HMM refits" in ln), "")
    return text, oos, refits


def _number(line: str) -> int:
    return int(line.split(":")[1].split("(")[0].strip().replace(",", ""))


def test_default_schedule_is_flagged_as_a_long_run(say):
    text, oos, refits = _projection(say)
    # 30% of 246k bars, scored every bar.
    assert _number(oos) == pytest.approx(246_000 * 0.30, rel=0.01)
    # Daily refits over that span.
    assert _number(refits) > 700
    assert "WARNING" in text
    assert "hours" in text


def test_coarser_retraining_keeps_every_oos_bar_and_cuts_refits(say):
    """This is the advice the warning gives, so it has to actually be true."""
    _, oos_default, refits_default = _projection(say)
    say.lines.clear()
    _, oos_weekly, refits_weekly = _projection(say, **{"walk_forward.retrain_every": 672})

    assert _number(oos_weekly) == _number(oos_default), (
        "raising retrain_every must not reduce the number of scored bars"
    )
    assert _number(refits_weekly) < _number(refits_default) / 5


def test_max_folds_is_reported_as_cutting_coverage(say):
    """max_folds caps folds, so the warning must not present it as free runtime."""
    text, oos, _ = _projection(say, **{"walk_forward.max_folds": 20})
    assert _number(oos) == 20
    assert "capped by max_folds" in text
    assert "it also throws away coverage" in text


def test_a_thin_oos_sample_is_warned_about(say):
    text, _, _ = _projection(say, **{"walk_forward.max_folds": 3,
                                     "walk_forward.test_step": 4})
    assert "too little" in text


def test_a_healthy_schedule_raises_no_warning(say):
    text, oos, refits = _projection(say, n_rows=4_000,
                                    **{"walk_forward.initial_train_size": 2_500,
                                       "walk_forward.minimum_train_bars": 0,
                                       "walk_forward.retrain_every": 96})
    assert _number(oos) == 1_500
    assert _number(refits) < 40
    assert "WARNING" not in text


def test_projection_is_silent_when_there_is_no_room_to_score(say):
    cfg = load_config()
    cfg.set("walk_forward.initial_train_size", 10_000)
    T._warn_if_walk_forward_is_enormous(cfg, pd.DataFrame(index=range(500)), 4, say)
    assert say.lines == []


# ---------------------------------------------------------------------------
# Config precedence
#
# A preset is a starting point, not an override. If the preset wins, then
# `--preset fast --set walk_forward.test_step=1` silently scores every 12th bar
# and throws away 92% of the data, which is exactly the failure the projection
# warning cannot see.
# ---------------------------------------------------------------------------


def _cfg(argv):
    return T.config_from_args(T.build_parser().parse_args(argv))


def test_explicit_set_beats_a_preset():
    cfg = _cfg(["--preset", "fast", "--set", "walk_forward.test_step=1",
                "--set", "walk_forward.max_folds=7"])
    assert cfg.get("walk_forward.test_step") == 1
    assert cfg.get("walk_forward.max_folds") == 7


def test_a_preset_still_beats_the_defaults():
    cfg = _cfg(["--preset", "fast"])
    assert cfg.get("walk_forward.test_step") == 12
    assert cfg.get("walk_forward.max_folds") == 3


def test_dedicated_flags_beat_an_explicit_set():
    cfg = _cfg(["--preset", "fast", "--set", "hmm.n_components=6", "--states", "3"])
    assert cfg.get("hmm.n_components") == 3


def test_set_still_works_without_a_preset():
    cfg = _cfg(["--set", "hmm.covariance_type=diag", "--set", "hmm.candidate_states=4,5"])
    assert cfg.get("hmm.covariance_type") == "diag"
    assert cfg.get("hmm.candidate_states") == [4, 5]


def test_data_flag_beats_a_set_of_the_same_key():
    cfg = _cfg(["--preset", "fast", "--set", "data.path=from_set.parquet",
                "--data", "from_flag.parquet"])
    assert cfg.get("data.path") == "from_flag.parquet"


def test_a_comma_list_override_stays_a_list():
    # '4,5' is not valid JSON, so it used to survive as a string and then get
    # iterated character by character, failing every candidate in the comparison.
    cfg = _cfg(["--set", "hmm.candidate_states=4,5"])
    assert cfg.get("hmm.candidate_states") == [4, 5]


def test_a_path_containing_commas_is_not_split():
    cfg = _cfg(["--set", "data.path=a,b.csv"])
    assert cfg.get("data.path") == "a,b.csv"


def test_a_mixed_comma_value_is_not_split():
    cfg = _cfg(["--set", "hmm.candidate_states=4,abc"])
    assert cfg.get("hmm.candidate_states") == "4,abc"


# ---------------------------------------------------------------------------
# --out-dir containment
#
# These four keys default to the hardcoded models/ directory. --out-dir used to
# redirect every other outputs.* key but not these, so any smoke run into a temp
# directory silently overwrote the trained model and its labelling with results
# from whatever data that run used.
# ---------------------------------------------------------------------------

_BUNDLE_KEYS = (
    "outputs.model_path",
    "outputs.scaler_path",
    "outputs.feature_config_path",
    "outputs.regime_labelling_path",
)


def test_out_dir_redirects_the_model_bundle():
    out = os.path.join("some", "scratch", "dir")
    cfg = _cfg(["--out-dir", out])
    for key in _BUNDLE_KEYS:
        assert cfg.get(key).startswith(out), f"{key} escapes --out-dir"


def test_the_bundle_stays_in_models_without_out_dir():
    cfg = _cfg([])
    for key in _BUNDLE_KEYS:
        assert cfg.get(key).startswith("models"), f"{key} should default to models/"


def test_model_path_flag_still_beats_out_dir():
    cfg = _cfg(["--out-dir", os.path.join("a", "b"), "--model-path", "custom.pkl"])
    assert cfg.get("outputs.model_path") == "custom.pkl"
