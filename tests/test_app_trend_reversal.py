"""Headless UI tests for Trend Reversal sections J-N and the overlay panels.

``AppTest`` runs the real Streamlit script.  The ledger is generated once from a
small synthetic walk-forward; these tests verify rendering, widget wiring and
causal filtering, not forecast skill.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

streamlit = pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.config import Config, load_config  # noqa: E402
from tests.conftest import make_ohlcv  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PAGE = "Trend Intelligence"
TIMELINE = "Timeline (at a time)"
ENV_VAR = "QUANTNET_TREND_REVERSAL_DIR"


def _fixture_config() -> Config:
    cfg = Config(load_config().as_dict())
    overrides = {
        "trend_reversal.data.min_history_bars": 200,
        "trend_reversal.labels.require_structure": False,
        "trend_reversal.labels.noise_atr": 0.4,
        "trend_reversal.labels.displacement_atr": 0.3,
        "trend_reversal.labels.cluster_bars": 6,
        "trend_reversal.walk_forward.initial_train_bars": 600,
        "trend_reversal.walk_forward.min_train_bars": 100,
        "trend_reversal.walk_forward.forecast_every_bars": 24,
        "trend_reversal.walk_forward.refit_every_bars": 96,
        "trend_reversal.walk_forward.warmup_bars": 80,
        "trend_reversal.walk_forward.max_origins": 8,
        "trend_reversal.models.lightgbm.enabled": False,
        "trend_reversal.models.xgboost.enabled": False,
        "trend_reversal.models.random_forest.enabled": False,
        "trend_reversal.models.logistic_regression.enabled": True,
    }
    for key, value in overrides.items():
        cfg.set(key, value)
    return cfg


@pytest.fixture(scope="module")
def app_data(tmp_path_factory) -> Path:
    frame = make_ohlcv(n=1200, seed=5)
    path = tmp_path_factory.mktemp("trend_reversal_app_data") / "candles.csv"
    frame.to_csv(path, index_label="timestamp")
    return path


@pytest.fixture(scope="module")
def populated_dir(tmp_path_factory) -> Path:
    from src.trend_reversal.config import settings_from_config
    from src.trend_reversal.walk_forward import run_walk_forward

    directory = tmp_path_factory.mktemp("trend_reversal_app_ledger")
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    try:
        cfg = _fixture_config()
        result = run_walk_forward(
            make_ohlcv(n=1200, seed=3),
            cfg=cfg,
            settings=settings_from_config(cfg),
            experiment_id="pytest-trend-reversal-app",
            write_ledger=True,
            write_artifacts=True,
            max_origins=8,
        )
        assert len(result.predictions) > 10
        assert len(result.outcomes) > 10
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
    return directory


@pytest.fixture()
def ledger_env(populated_dir):
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(populated_dir)
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    try:
        yield populated_dir
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous


def _open_page(directory: Path, data_path: Path, page: str = PAGE) -> AppTest:
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    try:
        at = AppTest.from_file(str(APP), default_timeout=900).run()
        assert not at.exception, at.exception
        data_input = next(w for w in at.sidebar.text_input if "OHLCV" in w.label)
        data_input.set_value(str(data_path)).run()
        assert not at.exception, at.exception
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, at.exception
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
    return at


def _control(at: AppTest, collection: str, label: str):
    for widget in getattr(at, collection):
        if (widget.label or "") == label:
            return widget
    raise AssertionError(
        f"no {collection} labelled {label!r}; saw "
        f"{[w.label for w in getattr(at, collection)]}"
    )


def _metric(at: AppTest, label: str):
    for item in at.metric:
        if item.label == label:
            return item
    raise AssertionError(f"no metric labelled {label!r}")


def test_untrained_page_states_no_probability_is_invented(tmp_path, app_data):
    at = _open_page(tmp_path / "empty", app_data)
    headings = [item.value for item in at.subheader]
    for expected in (
        "J. Reversal intelligence: current confirmation",
        "K. Directional probabilities (conditional, not additive)",
        "L. Historical reversal probability",
        "M. Reversal points and predicted vs actual",
        "N. Reversal validation, horizon view and diagnostics",
    ):
        assert expected in headings, headings
    assert any("Untrained" in item.value for item in at.warning)
    assert _metric(at, "P(confirmed reversal)").value == "N/A"
    assert _metric(at, "Risk class").value == "Unknown"
    assert not any(w.label == "Reversal model" for w in at.selectbox)
    text = "\n".join(str(item.value) for item in at.info)
    assert "No matured out-of-sample reversal rows" in text


def test_populated_page_renders_sections_j_to_n(ledger_env, app_data):
    at = _open_page(ledger_env, app_data)
    headings = [item.value for item in at.subheader]
    for expected in (
        "J. Reversal intelligence: current confirmation",
        "K. Directional probabilities (conditional, not additive)",
        "L. Historical reversal probability",
        "M. Reversal points and predicted vs actual",
        "N. Reversal validation, horizon view and diagnostics",
    ):
        assert expected in headings, headings
    assert any(w.label == "Reversal horizon" for w in at.selectbox)
    assert any(w.label == "Reversal model" for w in at.selectbox)
    assert _metric(at, "P(confirmed reversal)").value.endswith("%")
    assert _metric(at, "Horizon").value.startswith("6h / 24 bars")
    tables = [getattr(item, "value", None) for item in at.dataframe]
    assert any(
        isinstance(table, pd.DataFrame)
        and "transition" in table.columns
        and "active" in table.columns
        for table in tables
    )
    assert any(
        isinstance(table, pd.DataFrame)
        and {"precision", "recall", "roc_auc", "brier", "ece"} <= set(table.columns)
        for table in tables
    )
    assert any(button.label == "Run reversal walk-forward" for button in at.button)


def test_risk_bands_are_session_only_controls(ledger_env, app_data):
    at = _open_page(ledger_env, app_data)
    band = _control(at, "number_input", "Very Low up to (%)")
    assert band.value == 20
    band.set_value(95).run()
    assert not at.exception, at.exception
    assert _control(at, "number_input", "Very Low up to (%)").value == 95
    text = "\n".join(str(item.value) for item in at.markdown)
    assert "Risk-class thresholds (session only; config is never rewritten)" in text


def test_timeline_overlay_is_off_by_default(ledger_env, app_data):
    at = _open_page(ledger_env, app_data, page=TIMELINE)
    overlay = _control(at, "checkbox", "Enable reversal overlay")
    assert overlay.value is False
    assert "Trend Reversal overlay" in [item.value for item in at.subheader]
    captions = "\n".join(str(item.value) for item in at.caption)
    assert "Off by default" in captions
    assert "outcomes only once their horizon had matured" in captions


def test_additive_panels_render_on_volatility_and_walk_forward(tmp_path, app_data):
    at = _open_page(tmp_path / "empty", app_data, page="Volatility Forecast")
    assert "Trend reversal (confirmation only, research only)" in [
        item.value for item in at.subheader
    ]
    assert any("No reversal ledger yet" in item.value for item in at.caption)

    at = _open_page(tmp_path / "empty", app_data, page="Walk-forward")
    captions = "\n".join(str(item.value) for item in at.caption)
    assert "No reversal ledger yet, so there is no out-of-sample validation to show." in captions
