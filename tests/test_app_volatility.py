"""Headless UI tests for the Volatility Forecast page and the Timeline overlay.

`st.testing.v1.AppTest` runs the real app script, so these catch what unit tests
cannot: a page that reads a ledger column the engine does not write, a widget
signature that changed, or an overlay that raises on the default settings.

The populated ledger is built once for the module from a real candle slice, with
only the historical and HAR models and a single refit (the window is short and
this is a rendering test, not a forecast-skill test).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

streamlit = pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.config import Config, load_config  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
DATA_CANDIDATES = [
    Path(__file__).resolve().parents[1] / "data" / "btcusdt_15m.csv",
    Path(__file__).resolve().parents[1] / "data" / "sincestart.parquet",
    Path(__file__).resolve().parents[1] / "data" / "BTCUSDT_binance-futures_15m.parquet",
]
DATA = next((p for p in DATA_CANDIDATES if p.exists()), DATA_CANDIDATES[0])
PAGE = "Volatility Forecast"
ENV_VAR = "QUANTNET_VOLATILITY_DIR"


def _set_directory(directory: Path) -> None:
    os.environ[ENV_VAR] = str(directory)


def _open_app(directory: Path) -> AppTest:
    """Fresh app run with the volatility artifacts redirected to ``directory``.

    Streamlit's caches are process-global; they are cleared so a previous test's
    settings or ledger cannot leak into this one.
    """
    _set_directory(directory)
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    at = AppTest.from_file(str(APP), default_timeout=600)
    # The app ships with demo auth enabled by default; authenticate the test
    # session so the page navigation is reachable, as in test_app_helpers.py.
    at.session_state["auth_username"] = "admin"
    at.session_state["auth_role"] = "admin"
    at.session_state["auth_display_name"] = "Demo Administrator"
    at.run()
    assert not at.exception, at.exception
    return at


def _open_page(directory: Path) -> AppTest:
    at = _open_app(directory)
    at.sidebar.radio[0].set_value(PAGE).run()
    assert not at.exception, at.exception
    return at


def _control(at: AppTest, collection: str, label: str):
    for widget in getattr(at, collection):
        if (widget.label or "") == label:
            return widget
    raise AssertionError(
        f"no {collection} labelled {label!r}; saw {[w.label for w in getattr(at, collection)]}"
    )


def _text(at: AppTest, collection: str) -> str:
    return "\n".join(str(w.value) for w in getattr(at, collection))


def _tables(at: AppTest) -> list:
    return [
        element.value
        for element in at.dataframe
        if isinstance(getattr(element, "value", None), pd.DataFrame)
    ]


@pytest.fixture(scope="module")
def populated_dir(tmp_path_factory) -> Path:
    """Append two models' forecasts over a 3,200-bar slice to a temporary ledger."""
    from src.data_loader import load_ohlcv
    from src.volatility.config import settings_from_config
    from src.volatility.walk_forward import run_walk_forward

    directory = tmp_path_factory.mktemp("vf_app_ledger")
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    try:
        cfg = Config(load_config().as_dict())
        cfg.set("volatility_forecast.walk_forward.initial_train_bars", 640)
        cfg.set("volatility_forecast.walk_forward.min_train_bars", 300)
        cfg.set("volatility_forecast.walk_forward.refit_every_bars", None)
        cfg.set("volatility_forecast.har.min_train_rows", 100)
        cfg.set("volatility_forecast.evaluation.min_samples", 5)
        settings = settings_from_config(cfg)
        frame, _ = load_ohlcv(DATA, cfg)
        frame = frame.tail(3200)
        result = run_walk_forward(
            frame,
            settings,
            cfg=cfg,
            model_ids=["historical", "har_rv"],
            origins=list(range(640, len(frame), 24)),
            write_ledger=True,
        )
        assert len(result.forecasts) > 500
        assert len(result.evaluations) > 500
        assert result.failures.empty
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
    return directory


# --------------------------------------------------------------------------------------
# Volatility Forecast page
# --------------------------------------------------------------------------------------
def test_page_renders_all_sections_on_a_populated_ledger(populated_dir):
    at = _open_page(populated_dir)
    assert [h.value for h in at.header] == [PAGE]
    headings = [s.value for s in at.subheader]
    for expected in (
        "A. Current forecast overview",
        "B. Horizon",
        "C. Forecast vs realised volatility",
        "D. Comparison with the historical baseline",
        "F. Walk-forward metrics",
        "G. Calibration",
        "H. Model ranking (out-of-sample only)",
    ):
        assert expected in headings, headings
    assert any(
        button.label in ("Run forecast", "Run walk-forward evaluation") for button in at.button
    ), [button.label for button in at.button]


def test_page_reports_target_and_units(populated_dir):
    at = _open_page(populated_dir)
    text = _text(at, "caption")
    assert "sum of the next 24 squared" in text
    assert "fraction^2" in text
    assert "annualisation multiplies per-bar variance" in text
    assert "not price direction" in text


def test_page_plots_forecasts_and_realised_values(populated_dir):
    at = _open_page(populated_dir)
    assert len(at.get("vega_lite_chart")) >= 3
    assert len(at.dataframe) >= 4
    assert len(at.get("download_button")) >= 4
    # The forecast table distinguishes origin from maturity.
    columns = set()
    for element in at.dataframe:
        value = getattr(element, "value", None)
        if isinstance(value, pd.DataFrame):
            columns.update(str(c) for c in value.columns)
    assert "matures (UTC)" in columns, columns
    assert "QLIKE" in columns, columns


def test_horizon_selector_changes_the_scored_horizon(populated_dir):
    at = _open_page(populated_dir)
    horizon = _control(at, "selectbox", "Forecast horizon")
    assert horizon.value == "6h"
    horizon.set_value("24h").run()
    assert not at.exception, at.exception
    text = _text(at, "caption")
    assert "next 96 squared" in text
    # Rankings and metrics follow the selection rather than being precomputed once.
    assert len(at.dataframe) >= 4


def test_ranking_is_explicitly_out_of_sample(populated_dir):
    at = _open_page(populated_dir)
    text = _text(at, "caption")
    assert "Ranking uses out-of-sample QLIKE only" in text
    assert "in-sample fit never enters" in text
    assert "A rank is not an improvement claim" in text
    body = (_text(at, "caption") + _text(at, "markdown") + _text(at, "info")).lower()
    assert "sharpe" not in body
    assert "profit" not in body
    # The only PnL mention is the explicit disclaimer that none is produced.
    assert "return or pnl is produced" in body


def test_immature_outcomes_are_never_scored_on_the_page(populated_dir):
    at = _open_page(populated_dir)
    text = _text(at, "caption")
    assert "Immature rows are stored but never scored" in text
    assert "'immature' is not a zero error" in text


def test_page_works_with_an_empty_ledger(tmp_path):
    at = _open_page(tmp_path / "empty")
    assert [h.value for h in at.header] == [PAGE]
    assert any("No forecast ledger exists yet" in item.value for item in at.info)
    # The run block is still offered, and nothing pretends to have metrics.
    assert any(
        button.label in ("Run forecast", "Run walk-forward evaluation") for button in at.button
    )


def test_run_forecast_button_appends_to_the_ledger(tmp_path):
    directory = tmp_path / "run"
    at = _open_page(directory)
    models = at.multiselect(key="vf_run_models")
    models.set_value(["historical"]).run()
    assert not at.exception, at.exception
    button = _control(at, "button", "Run forecast")
    button.click().run()
    assert not at.exception, at.exception
    assert any("finished" in item.value and "forecasts" in item.value for item in at.success)
    ledger = directory / "ledger.parquet"
    assert ledger.exists()
    from src.volatility.ledger import load_forecasts

    forecasts = load_forecasts(ledger)
    assert len(forecasts) == 8  # one model, eight configured horizons (15m..24h)
    assert (forecasts["model_id"] == "historical").all()
    assert forecasts["horizon_label"].nunique() == 8
    # Latest-candle forecasts fit on the trailing interactive window, not all ~256k bars.
    assert int(forecasts["n_train"].max()) <= 15000


# --------------------------------------------------------------------------------------
# Timeline overlay
# --------------------------------------------------------------------------------------
def _open_timeline(directory: Path) -> AppTest:
    at = _open_app(directory)
    at.sidebar.radio[0].set_value("Timeline (at a time)").run()
    assert not at.exception, at.exception
    return at


def test_timeline_overlay_is_off_by_default(populated_dir):
    at = _open_timeline(populated_dir)
    overlay = _control(at, "checkbox", "Enable volatility overlay")
    assert overlay.value is False
    assert "Volatility overlay" in [s.value for s in at.subheader]
    assert any("Off by default" in item.value for item in at.caption)
    # Nothing from the ledger is drawn until the reader asks for it.
    assert not any("Forecast rows (immature)" == m.label for m in at.metric)


def test_timeline_overlay_uses_the_persisted_ledger(populated_dir):
    at = _open_timeline(populated_dir)
    _control(at, "checkbox", "Enable volatility overlay").set_value(True).run()
    assert not at.exception, at.exception
    assert "Volatility overlay" in [s.value for s in at.subheader]
    assert len(at.get("vega_lite_chart")) >= 1
    labels = [m.label for m in at.metric]
    for expected in (
        "Realised volatility (annualised)",
        "Regime at the cutoff",
        "Latest forecast origin",
        "Forecast rows (immature)",
    ):
        assert expected in labels, labels
    # Forecast and realised values are plotted as distinct observations.
    text = _text(at, "caption")
    assert "Circles are forecasts drawn at their **origin**" in text
    assert "hollow" in text
    assert "never the same observation" in text
    columns = set()
    for element in at.dataframe:
        value = getattr(element, "value", None)
        if isinstance(value, pd.DataFrame):
            columns.update(str(c) for c in value.columns)
    assert "matures (UTC)" in columns, columns
    assert "forecast vol (ann.)" in columns, columns


def test_timeline_overlay_shows_the_latest_forecast_per_model(populated_dir):
    """Section A's snapshot exists here too, one row per selected model."""
    at = _open_timeline(populated_dir)
    _control(at, "checkbox", "Enable volatility overlay").set_value(True).run()
    assert not at.exception, at.exception

    tables = [
        table
        for table in _tables(at)
        if "h-bar vol" in {str(c) for c in table.columns}
    ]
    assert tables, [list(t.columns) for t in _tables(at)]
    snapshot = tables[0]
    assert set(snapshot.columns) == {
        "model",
        "origin (UTC)",
        "forecast vol (ann.)",
        "h-bar vol",
        "h-bar move ($)",
        "realised vol (ann.)",
        "regime at origin",
        "origin age (h)",
        "outcome",
        "version",
        "config",
    }, list(snapshot.columns)
    assert snapshot["h-bar move ($)"].str.fullmatch(r"\$[\d,]+\.\d{2}").all(), list(
        snapshot["h-bar move ($)"]
    )
    # The default model selection is historical + HAR-RV, and one row each.
    assert len(snapshot) == 2, snapshot
    assert snapshot["model"].nunique() == len(snapshot)
    from src.volatility.config import model_label

    assert set(snapshot["model"]) == {model_label("historical"), model_label("har_rv")}, list(
        snapshot["model"]
    )
    # Every value is rendered, never a bare NaN, and the age is measured from the cutoff.
    assert not snapshot.astype(str).apply(lambda col: col.str.contains("nan", case=False)).any().any()
    ages = pd.to_numeric(snapshot["origin age (h)"], errors="coerce")
    assert ages.notna().all(), list(snapshot["origin age (h)"])
    assert (ages >= 0).all(), list(ages)
    assert "Latest forecast per selected model" in _text(at, "markdown")


def test_timeline_overlay_can_add_regime_and_change_event_layers(populated_dir):
    at = _open_timeline(populated_dir)
    _control(at, "checkbox", "Enable volatility overlay").set_value(True).run()
    before = len(at.get("vega_lite_chart"))
    for label in ("Expansion / contraction", "HMM regimes", "CUSUM events", "BOCPD events"):
        _control(at, "checkbox", label).set_value(True)
    at.run()
    assert not at.exception, at.exception
    assert len(at.get("vega_lite_chart")) >= before
    assert "Expansion / contraction" in _text(at, "markdown")


def test_timeline_overlay_explains_an_empty_ledger(tmp_path):
    at = _open_timeline(tmp_path / "empty_timeline")
    _control(at, "checkbox", "Enable volatility overlay").set_value(True).run()
    assert not at.exception, at.exception
    assert any(
        "forecast ledger is empty" in item.value
        for item in at.info
    ), [item.value for item in at.info]


@pytest.fixture(scope="module")
def stale_dir(tmp_path_factory) -> Path:
    """A ledger that stops before the active candles do.

    Built from a slice whose last 1,200 bars are dropped, so every stored forecast matured
    before the most recent candles. That is the ordinary state after a run on an older file
    (or an older bar), and it used to render as an empty overlay with ``N/A`` / ``0 (0)``
    and no explanation.
    """
    from src.data_loader import load_ohlcv
    from src.volatility.config import settings_from_config
    from src.volatility.walk_forward import run_walk_forward

    directory = tmp_path_factory.mktemp("vf_stale_ledger")
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = str(directory)
    try:
        cfg = Config(load_config().as_dict())
        cfg.set("volatility_forecast.walk_forward.initial_train_bars", 640)
        cfg.set("volatility_forecast.walk_forward.min_train_bars", 300)
        cfg.set("volatility_forecast.walk_forward.refit_every_bars", None)
        cfg.set("volatility_forecast.har.min_train_rows", 100)
        settings = settings_from_config(cfg)
        frame, _ = load_ohlcv(DATA, cfg)
        frame = frame.tail(3200).iloc[:-1200]
        result = run_walk_forward(
            frame,
            settings,
            cfg=cfg,
            model_ids=["historical", "har_rv"],
            origins=list(range(640, len(frame), 24)),
            write_ledger=True,
        )
        assert len(result.forecasts) > 100
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
    return directory


def test_timeline_overlay_explains_a_ledger_older_than_the_window(stale_dir):
    """Forecasts that exist but matured before the window are explained, not hidden."""
    at = _open_timeline(stale_dir)
    _control(at, "checkbox", "Enable volatility overlay").set_value(True).run()
    assert not at.exception, at.exception
    # A 500-bar window at the last candle starts after the ledger's newest forecast.
    _control(at, "selectbox", "Bars shown").set_value(500).run()
    assert not at.exception, at.exception

    warnings = " ".join(str(item.value) for item in at.warning)
    assert "Nothing to overlay in this window" in warnings, warnings
    assert "older than the candles in this window" in warnings, warnings
    assert "never invents a forecast" in warnings, warnings

    values = {metric.label: metric.value for metric in at.metric}
    assert values["Latest forecast origin"] == "none in window"
    assert values["Forecast rows (immature)"].startswith("0 (0)")

    # The snapshot deliberately ignores the drawn window, so the reader still sees the
    # newest reading per model instead of an empty overlay with no numbers at all.
    tables = [
        table for table in _tables(at) if "h-bar vol" in {str(c) for c in table.columns}
    ]
    assert tables, [list(t.columns) for t in _tables(at)]
    snapshot = tables[0]
    assert len(snapshot) == 2, snapshot
    from src.volatility.config import model_label

    assert set(snapshot["model"]) == {model_label("historical"), model_label("har_rv")}, list(
        snapshot["model"]
    )
    ages = pd.to_numeric(snapshot["origin age (h)"], errors="coerce")
    assert ages.notna().all(), list(snapshot["origin age (h)"])
    assert (ages >= 0).all(), list(ages)
    captions = _text(at, "caption")
    assert "precede the drawn window" in captions, captions

    # The realised series is still drawn, so the window itself is not blank.
    assert len(at.get("vega_lite_chart")) >= 1
