"""Headless UI tests for the Trend Intelligence page.

``st.testing.v1.AppTest`` runs the real app script, so these catch what unit tests
cannot: a page that reads a ledger column the engine does not write, a widget
signature that changed, or a chart that raises on the default settings.

The populated ledger is built once for the module from a synthetic candle slice
with short windows.  This is a rendering test, not a forecast-skill test.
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
ENV_VAR = "QUANTNET_TREND_DIR"

_SMALL_INDICATORS = {
    "adx_period": 5,
    "adxr_period": 5,
    "aroon_period": 5,
    "efficiency_window": 5,
    "choppiness_period": 5,
    "ema_fast": 5,
    "ema_slow": 8,
    "slope_lookback": 3,
    "r2_window": 10,
    "persistence_window": 5,
    "displacement_window": 5,
    "atr_period": 5,
}


def _fixture_config() -> Config:
    cfg = Config(load_config().as_dict())
    for key, value in _SMALL_INDICATORS.items():
        cfg.set(f"trend_intelligence.indicators.{key}", value)
    for key, value in {
        "data.min_history_bars": 60,
        "walk_forward.initial_train_bars": 500,
        "walk_forward.min_train_bars": 200,
        "walk_forward.forecast_every_bars": 24,
        "walk_forward.refit_every_bars": None,
        "walk_forward.max_origins": 12,
        "walk_forward.warmup_bars": 60,
        "walk_forward.min_calibration_rows": 50,
        "evaluation.min_samples": 10,
        "evaluation.bootstrap_reps": 40,
        "evaluation.bootstrap_block_bars": 8,
        "regime.enabled": True,
        "regime.n_components": 2,
        "regime.n_iter": 20,
        "regime.n_init": 1,
        "regime.burnin_bars": 150,
        "models.xgboost.enabled": False,
        "models.catboost.enabled": False,
        "models.tcn.enabled": False,
        "models.lstm.enabled": False,
        "models.lightgbm.n_estimators": 40,
        "models.lightgbm.num_leaves": 15,
    }.items():
        cfg.set(f"trend_intelligence.{key}", value)
    return cfg


def _open_page(directory: Path, data_path: Path) -> AppTest:
    """Fresh app run with trend artifacts redirected to ``directory``.

    Streamlit caches are process-global; they are cleared so a previous test's
    settings or ledger cannot leak into this one.  The candle file is supplied
    explicitly: the repository fixture can be replaced by the user's own
    download, and these tests must not depend on that file still existing.
    """
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    try:
        at = AppTest.from_file(str(APP), default_timeout=900).run()
        assert not at.exception, at.exception
        data_input = next(
            widget for widget in at.sidebar.text_input if "OHLCV" in widget.label
        )
        data_input.set_value(str(data_path)).run()
        assert not at.exception, at.exception
        at.sidebar.radio[0].set_value(PAGE).run()
        assert not at.exception, at.exception
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
    return at


@pytest.fixture(scope="module")
def app_data(tmp_path_factory) -> Path:
    """A deterministic candle file for the live assessment section."""
    from tests.conftest import make_ohlcv

    frame = make_ohlcv(n=2600, seed=5)
    path = tmp_path_factory.mktemp("trend_app_data") / "candles.csv"
    frame.to_csv(path, index_label="timestamp")
    return path


def _text(at: AppTest, collection: str) -> str:
    return "\n".join(str(w.value) for w in getattr(at, collection))


def _tables(at: AppTest) -> list:
    return [
        element.value
        for element in at.dataframe
        if isinstance(getattr(element, "value", None), pd.DataFrame)
    ]


def _control(at: AppTest, collection: str, label: str):
    for widget in getattr(at, collection):
        if (widget.label or "") == label:
            return widget
    raise AssertionError(
        f"no {collection} labelled {label!r}; saw "
        f"{[w.label for w in getattr(at, collection)]}"
    )


@pytest.fixture()
def ledger_env(populated_dir):
    """Keep the trend ledger redirected for every rerun inside one test."""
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


def _open_timeline(data_path: Path) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=900).run()
    assert not at.exception, at.exception
    data_input = next(w for w in at.sidebar.text_input if "OHLCV" in w.label)
    data_input.set_value(str(data_path)).run()
    assert not at.exception, at.exception
    at.sidebar.radio[0].set_value("Timeline (at a time)").run()
    assert not at.exception, at.exception
    return at


@pytest.fixture(scope="module")
def populated_dir(tmp_path_factory) -> Path:
    """Append three models' forecasts over a synthetic slice to a temporary ledger."""
    from src.trend_intelligence.config import settings_from_config
    from src.trend_intelligence.walk_forward import run_walk_forward

    directory = tmp_path_factory.mktemp("trend_app_ledger")
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    try:
        cfg = _fixture_config()
        settings = settings_from_config(cfg)
        frame = make_ohlcv(n=2200, seed=77)
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-trend-app",
            write_ledger=True,
            write_artifacts=True,
            max_origins=12,
        )
        assert len(result.predictions) > 50
        assert len(result.outcomes) > 20
        assert {"persistence", "lightgbm"}.issubset(set(result.predictions["model"]))
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
    return directory


# --------------------------------------------------------------------------------------
# Page structure
# --------------------------------------------------------------------------------------
def test_page_renders_all_sections_on_a_populated_ledger(populated_dir, app_data):
    at = _open_page(populated_dir, app_data)
    assert [h.value for h in at.header] == [PAGE]
    headings = [s.value for s in at.subheader]
    for expected in (
        "A. Current trend assessment",
        "B. Forecast scores by horizon",
        "C. Probability analysis",
        "D. Visualisations",
        "E. Walk-forward metrics",
        "F. Calibration and classification quality",
        "G. Does the causal HMM add value?",
        "H. Coverage and failures",
        "I. Experiment artifacts",
    ):
        assert expected in headings, headings
    assert any(button.label == "Run trend walk-forward" for button in at.button)


def test_page_offers_a_predict_only_refresh_when_the_ledger_is_behind(
    populated_dir, app_data
):
    at = _open_page(populated_dir, app_data)
    assert "Stale forecast" in _text(at, "warning")
    labels = [str(button.label) for button in at.button]
    assert any("Fast refresh" in label for label in labels), labels


def test_page_separates_strength_and_direction(populated_dir, app_data):
    at = _open_page(populated_dir, app_data)
    text = _text(at, "caption") + _text(at, "markdown")
    assert "strength" in text.lower()
    assert "direction" in text.lower()
    assert "direction-agnostic" in text
    assert "NEUTRAL" in text
    assert "not eleven independent confirmations" in text


def test_page_renders_multiple_visualisations_and_tables(populated_dir, app_data):
    at = _open_page(populated_dir, app_data)
    assert len(at.get("vega_lite_chart")) >= 5
    assert len(at.dataframe) >= 6
    columns = set()
    for table in _tables(at):
        columns.update(str(c) for c in table.columns)
    assert "forecast score" in columns
    assert "horizon" in columns
    assert "probability" in columns


def test_page_staleness_row_uses_the_candle_index_not_a_table_position(
    populated_dir, app_data
):
    """Regression: a per-class table once overwrote `frame`, so the last candle
    became a row number and `pd.Timestamp(row)` rendered as 1970-01-01."""
    at = _open_page(populated_dir, app_data)
    tables = [
        table for table in _tables(at) if "bars behind" in table.columns
    ]
    assert tables, "the staleness table was not rendered"
    # Section F must have rendered its per-class table, otherwise this fixture
    # would not exercise the shadowing path at all.
    assert any("task" in table.columns for table in _tables(at))
    row = tables[0].iloc[0]
    assert "1970" not in str(row["last candle (UTC)"])
    assert row["last candle (UTC)"] != "N/A"
    assert int(row["bars behind"]) >= 0
    assert bool(row["stale"]) in (True, False)


def test_page_shows_forecast_terminology_without_pretending_it_is_history(populated_dir, app_data):
    at = _open_page(populated_dir, app_data)
    text = _text(at, "caption")
    assert "future quantities" in text
    assert "never drawn as if they were realised" in text
    assert "not history" in text or "are not history" in text


def test_page_reports_calibration_and_coverage_honestly(populated_dir, app_data):
    at = _open_page(populated_dir, app_data)
    text = _text(at, "caption") + _text(at, "warning")
    assert "calibration" in text.lower()
    assert "1,000 matured out-of-sample" in text
    assert "no coverage is fabricated" in text
    assert "not a significance claim" in text


def test_page_labels_trading_diagnostics_as_research(populated_dir, app_data):
    at = _open_page(populated_dir, app_data)
    body = _text(at, "caption") + _text(at, "warning")
    assert "research only" in body.lower()
    assert "not a profitability claim" in body.lower()
    assert "changes no existing signal" in body.lower()


def test_page_works_with_an_empty_ledger(tmp_path, app_data):
    at = _open_page(tmp_path / "empty", app_data)
    assert [h.value for h in at.header] == [PAGE]
    assert any("No trend forecast ledger exists yet" in item.value for item in at.info)
    assert any(button.label == "Run trend walk-forward" for button in at.button)
    # The current assessment still works from candles alone.
    assert any("Trend strength" in metric.label for metric in at.metric)


# --------------------------------------------------------------------------------------
# Timeline overlay
# --------------------------------------------------------------------------------------
def test_timeline_trend_overlay_is_off_by_default(ledger_env, app_data):
    at = _open_timeline(app_data)
    overlay = _control(at, "checkbox", "Enable trend overlay")
    assert overlay.value is False
    assert "Trend Intelligence overlay" in [s.value for s in at.subheader]
    assert any("Off by default" in item.value for item in at.caption)
    # Nothing from the ledger is drawn until the reader asks for it.
    assert not any("Causal trend strength" == m.label for m in at.metric)


def test_timeline_trend_overlay_reads_the_causal_ledger(ledger_env, app_data):
    at = _open_timeline(app_data)
    _control(at, "checkbox", "Enable trend overlay").set_value(True).run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    for expected in (
        "Causal trend strength",
        "Latest forecast origin",
        "Forecast score (6h)",
        "Matured outcomes shown",
    ):
        assert expected in labels, labels
    tables = _tables(at)
    assert any("forecast score" in table.columns for table in tables)
    assert any("realised score" in table.columns for table in tables)
    text = _text(at, "caption")
    assert "forecasts drawn at their origin" in text
    assert "realised" in text
    assert "never the same observation" in text


def test_timeline_trend_overlay_ignores_forecasts_after_the_cutoff(
    ledger_env, app_data
):
    at = _open_timeline(app_data)
    cutoff = pd.Timestamp("2024-01-10 00:00:00")
    at.datetime_input[0].set_value(cutoff.to_pydatetime()).run()
    assert not at.exception, at.exception
    _control(at, "checkbox", "Enable trend overlay").set_value(True).run()
    assert not at.exception, at.exception
    metric = next(m for m in at.metric if m.label == "Latest forecast origin")
    shown = pd.Timestamp(metric.value).tz_localize("UTC")
    assert shown <= cutoff.tz_localize("UTC")


def test_timeline_trend_overlay_explains_an_empty_ledger(
    tmp_path, app_data, monkeypatch
):
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "empty_trend_timeline"))
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    at = _open_timeline(app_data)
    _control(at, "checkbox", "Enable trend overlay").set_value(True).run()
    assert not at.exception, at.exception
    assert any("trend ledger is empty" in item.value.lower() for item in at.info)
