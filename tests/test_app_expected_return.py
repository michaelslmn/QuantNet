"""Headless UI tests for the Expected Return Forecast page and Timeline overlay.

``st.testing.v1.AppTest`` runs the real app script, so these catch what unit
tests cannot: a page that reads a ledger column the engine does not write, a
widget that changed name, or a chart that raises on the default settings.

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
DATA_CANDIDATES = [
    Path(__file__).resolve().parents[1] / "data" / "btcusdt_15m.csv",
    Path(__file__).resolve().parents[1] / "data" / "sincestart.parquet",
    Path(__file__).resolve().parents[1] / "data" / "BTCUSDT_binance-futures_15m.parquet",
]
DATA = next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])
PAGE = "Expected Return Forecast"
TIMELINE = "Timeline (at a time)"
ENV_VAR = "QUANTNET_EXPECTED_RETURN_DIR"


def _fixture_config() -> Config:
    cfg = Config(load_config().as_dict())
    for key, value in {
        "expected_return.enabled": True,
        "expected_return.data.min_history_bars": 200,
        "expected_return.regime.enabled": False,
        "expected_return.walk_forward.initial_train_bars": 400,
        "expected_return.walk_forward.min_train_bars": 150,
        "expected_return.walk_forward.forecast_every_bars": 40,
        "expected_return.walk_forward.refit_every_bars": 200,
        "expected_return.walk_forward.validation_fraction": 0.15,
        "expected_return.walk_forward.warmup_bars": 50,
        "expected_return.walk_forward.max_origins": 8,
        "expected_return.evaluation.min_samples": 5,
        "expected_return.evaluation.bootstrap_reps": 20,
        "expected_return.evaluation.bootstrap_block_bars": 8,
        "expected_return.models.lightgbm.enabled": False,
        "expected_return.models.xgboost.enabled": False,
        "expected_return.models.quantile.enabled": False,
        "expected_return.models.catboost.enabled": False,
        "expected_return.models.ensemble.mode": "off",
        "expected_return.models.ridge.enabled": True,
        "expected_return.models.zero.enabled": True,
    }.items():
        cfg.set(key, value)
    return cfg


@pytest.fixture(scope="module")
def app_data(tmp_path_factory) -> Path:
    frame = make_ohlcv(n=2600, seed=5)
    path = tmp_path_factory.mktemp("expected_return_app_data") / "candles.csv"
    frame.to_csv(path, index_label="timestamp")
    return path


@pytest.fixture(scope="module")
def populated_dir(tmp_path_factory) -> Path:
    """Run one small walk-forward and keep its ledger in a temporary directory."""
    from src.expected_return.config import settings_from_config
    from src.expected_return.walk_forward import run_walk_forward

    directory = tmp_path_factory.mktemp("expected_return_app_ledger")
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    try:
        cfg = _fixture_config()
        settings = settings_from_config(cfg)
        frame = make_ohlcv(n=1200, seed=77)
        result = run_walk_forward(
            frame,
            cfg=cfg,
            settings=settings,
            experiment_id="pytest-expected-return-app",
            write_ledger=True,
            write_artifacts=True,
            max_origins=8,
        )
        assert len(result.predictions) > 50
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
        data_input = next(
            widget for widget in at.sidebar.text_input if "OHLCV" in widget.label
        )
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


def test_page_reports_an_empty_ledger_without_fabricating_metrics(tmp_path, app_data):
    empty = tmp_path / "empty_expected_return"
    at = _open_page(empty, app_data)
    assert [h.value for h in at.header] == [PAGE]
    assert any("ledger is empty" in item.value.lower() for item in at.warning)
    assert any("Run a walk-forward now" in str(exp.label) for exp in at.expander)
    assert any(button.label == "Run expected-return walk-forward" for button in at.button)


def test_page_renders_sections_a_to_h_on_a_populated_ledger(ledger_env, app_data):
    at = _open_page(ledger_env, app_data)
    headings = [item.value for item in at.subheader]
    for expected in (
        "A. Status and provenance",
        "B. Controls",
        "C. Latest causal forecast (6h)",
        "D. Forecast term structure",
        "E. Forecast history and realised outcomes",
        "F. Model comparison (6h, matured only)",
        "G. Horizon-aligned uncertainty",
        "H. Validation and research-only diagnostics",
    ):
        assert expected in headings, headings
    assert any(widget.label == "Horizon" for widget in at.selectbox)
    assert any(widget.label == "Model" for widget in at.selectbox)
    assert len(at.dataframe) >= 3
    text = "\n".join(str(item.value) for item in at.caption)
    assert "Research only" in text or "research only" in text
    assert "horizon" in text.lower()


def test_page_never_draws_a_forecast_after_the_cutoff(ledger_env, app_data):
    at = _open_page(ledger_env, app_data)
    predictions = pd.read_parquet(ledger_env / "predictions.parquet")
    cutoff = pd.Timestamp(predictions["timestamp"].sort_values().iloc[3])
    cutoff_input = _control(at, "text_input", "Causal cutoff (UTC ISO)")
    cutoff_input.set_value(cutoff.isoformat()).run()
    assert not at.exception, at.exception
    origins = []
    for element in at.dataframe:
        table = getattr(element, "value", None)
        if isinstance(table, pd.DataFrame) and "origin (UTC)" in table.columns:
            origins.extend(pd.to_datetime(table["origin (UTC)"], utc=True).tolist())
    assert origins, "no causal forecast table was rendered"
    assert max(origins) <= cutoff


def test_timeline_overlay_is_off_by_default(ledger_env, app_data):
    at = _open_page(ledger_env, app_data, page=TIMELINE)
    overlay = _control(at, "checkbox", "Enable expected-return overlay")
    assert overlay.value is False
    assert "Expected Return overlay" in [item.value for item in at.subheader]
    assert any("Off by default" in item.value for item in at.caption)
    assert not any(m.label.startswith("Expected return (") for m in at.metric)


def test_timeline_overlay_reads_only_forecasts_known_at_the_cutoff(ledger_env, app_data):
    at = _open_page(ledger_env, app_data, page=TIMELINE)
    cutoff = pd.Timestamp("2024-01-10 00:00:00")
    at.datetime_input[0].set_value(cutoff.to_pydatetime()).run()
    assert not at.exception, at.exception
    _control(at, "checkbox", "Enable expected-return overlay").set_value(True).run()
    assert not at.exception, at.exception
    metric = next(m for m in at.metric if m.label == "Latest forecast origin")
    shown = pd.Timestamp(metric.value).tz_localize("UTC")
    assert shown <= cutoff.tz_localize("UTC")
    text = "\n".join(str(item.value) for item in at.caption)
    assert "pending" in text.lower()
