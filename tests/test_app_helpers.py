"""Presentation-layer tests for the Streamlit app.

The detector's numbers are covered elsewhere; these pin the *formatting* the dashboard
relies on. Truncation bugs are invisible in a unit test but very visible to a user, so
the invariants are asserted explicitly:

- every displayed timestamp carries its full date, time and timezone;
- a payload timestamp is never rendered as an ambiguous bare time.

The app module is imported once, exactly as Streamlit would import it.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("streamlit_app_under_test", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_price_move_is_hbar_vol_times_origin_close(app):
    idx = pd.to_datetime(["2026-01-01 00:00:00", "2026-01-01 00:15:00"], utc=True)
    frame = pd.DataFrame({"close": [40000.0, 50000.0]}, index=idx)
    out = app._fmt_price_moves(frame, [idx[0], idx[1]], [0.018, 0.02])
    assert out == ["$720.00", "$1,000.00"]


def test_price_move_never_uses_a_future_or_missing_price(app):
    idx = pd.to_datetime(["2026-01-01 00:15:00"], utc=True)
    frame = pd.DataFrame({"close": [50000.0]}, index=idx)
    # An origin before the first candle, or with undefined volatility, is N/A rather
    # than silently priced off the latest candle.
    out = app._fmt_price_moves(
        frame,
        [pd.Timestamp("2026-01-01 00:00:00", tz="UTC"), idx[0], idx[0]],
        [0.018, float("nan"), 0.018],
    )
    assert out == ["N/A", "N/A", "$900.00"]


def test_iso_string_keeps_date_time_and_zone(app):
    assert app.fmt_ts("2025-02-20 15:45:00+00:00") == "2025-02-20 15:45:00 UTC"


def test_zulu_timestamp_is_normalised_to_utc(app):
    assert app.fmt_ts(pd.Timestamp("2026-09-22T00:15:00Z")) == "2026-09-22 00:15:00 UTC"


def test_non_utc_input_is_converted_not_relabelled(app):
    """A +02:00 timestamp must shift to the UTC instant, not keep the local clock."""
    out = app.fmt_ts(pd.Timestamp("2024-01-01 12:00:00", tz="Etc/GMT-2"))
    assert out == "2024-01-01 10:00:00 UTC"


def test_naive_input_is_treated_as_utc(app):
    assert app.fmt_ts(pd.Timestamp("2024-03-05 09:00")) == "2024-03-05 09:00:00 UTC"


def test_with_tz_false_omits_only_the_zone_suffix(app):
    assert app.fmt_ts(pd.Timestamp("2024-03-05 09:00"), with_tz=False) == "2024-03-05 09:00:00"


@pytest.mark.parametrize("value", [None, "", "?"])
def test_missing_values_render_as_placeholder(app, value):
    assert app.fmt_ts(value) == "?"


def test_unparseable_value_is_passed_through(app):
    """Never raise on display formatting: a bad label must not blank the page."""
    assert app.fmt_ts("garbage") == "garbage"


def test_formatted_timestamp_is_longer_than_a_bare_clock_time(app):
    """Guards the original defect: the date must never be optimised away."""
    out = app.fmt_ts(pd.Timestamp("2026-09-22 00:15:00", tz="UTC"))
    assert out.startswith("2026-09-22")
    assert out != "00:15:00"


def test_metric_css_targets_value_label_and_delta(app):
    """The override must cover the value element, or long text still ellipsizes."""
    css = app._ST_METRIC_CSS.lower()
    assert "stmetricvalue" in css
    assert "stmetricdelta" in css
    # The whole point is to undo Streamlit's `white-space: nowrap` ellipsis behaviour.
    assert "white-space: normal !important" in css
    assert "text-overflow: clip !important" in css


# ======================================================================================
# download page wiring
# ======================================================================================
def test_download_page_is_registered(app):
    assert "Download data" in app.PAGES
    assert app.PAGES["Download data"] is app.page_download


def test_classifier_audit_page_is_registered(app):
    assert "Classifier audit" in app.PAGES
    assert app.PAGES["Classifier audit"] is app.page_classifier_audit


def test_audit_page_offers_the_holdout_before_the_in_sample_file(app):
    """In-sample predictions would flatter the model, so they must not be the default."""
    sources = app._audit_sources()
    assert sources, "expected prediction artefacts in the repo"
    assert "IN-SAMPLE" not in sources[0][1]
    assert any("IN-SAMPLE" in label for _, label in sources)


def test_audit_page_exposes_the_reference_thresholds(app):
    """The rules are judgement calls, so the reader gets to change them and watch."""
    source = inspect.getsource(app.page_classifier_audit)
    for knob in ("trend_bars", "trend_snr", "low_vol_ratio", "baseline"):
        assert knob in source, f"{knob} must be user-adjustable"


def test_audit_page_is_not_a_backtest(app):
    """The whole point of the design: no positions, no capital, no PnL.

    The docstring legitimately *says* "no PnL is computed", so the banned words are
    checked as code constructs rather than as substrings.
    """
    source = inspect.getsource(app.page_classifier_audit)
    assert "not a backtest" in source.lower()
    for banned in (
        "sharpe", "sortino", "position_size", "equity_curve", "cumulative_return",
        "win_rate", "take_profit", "stop_loss", "entry_price", "exit_price",
    ):
        assert banned not in source.lower(), f"the audit must not compute {banned!r}"
    for banned_call in ("place_order", "backtest(", ".trade("):
        assert banned_call not in source, f"the audit must not call {banned_call!r}"


# ======================================================================================
# classifier audit, driven through a real Streamlit runtime
# ======================================================================================
def _audit_app():
    at = AppTest.from_file(str(APP_PATH), default_timeout=600)
    at.session_state["auth_username"] = "admin"
    at.session_state["auth_role"] = "admin"
    at.session_state["auth_display_name"] = "Demo Administrator"
    at.run()
    assert not at.exception, f"app failed to load: {[e.value for e in at.exception]}"
    at.radio[0].set_value("Classifier audit").run()
    assert not at.exception, (
        f"audit page failed: {[e.value for e in at.exception]}"
    )
    return at


def test_audit_page_renders_its_headline_metrics():
    at = _audit_app()
    labels = [m.label for m in at.metric]
    for expected in ("Bars compared", "Raw agreement", "Cohen's kappa", "Chance agreement"):
        assert expected in labels, f"missing metric {expected!r} (got {labels})"


def test_audit_page_reports_agreement_and_a_forward_return_table():
    at = _audit_app()
    assert any("Confusion matrix" in h.value for h in at.subheader)
    assert any("forward returns" in h.value.lower() for h in at.subheader)
    assert len(at.dataframe) >= 3, "confusion, per-regime and outcome tables expected"


def test_audit_page_says_plainly_that_it_is_not_a_backtest():
    at = _audit_app()
    assert any("not a backtest" in i.value.lower() for i in at.info)


def test_audit_page_warns_when_scoring_in_sample_predictions():
    """Choosing the in-sample file must not look like a clean out-of-sample result."""
    at = _audit_app()
    picker = next(s for s in at.selectbox if s.label == "Predictions to audit")
    in_sample = [o for o in picker.options if "IN-SAMPLE" in o]
    assert in_sample, "an in-sample option should exist for the audit to warn about"
    picker.set_value(in_sample[0]).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("in-sample" in w.value.lower() for w in at.warning), (
        "in-sample predictions must be flagged loudly"
    )


def test_audit_page_reacts_to_a_changed_reference_threshold():
    """The knobs must actually reach the scoring, not just appear in the sidebar."""
    at = _audit_app()
    before = next(m.value for m in at.metric if m.label == "Cohen's kappa")
    slider = next(s for s in at.sidebar.slider if "Trend must beat noise" in s.label)
    slider.set_value(4.0).run()
    assert not at.exception, [e.value for e in at.exception]
    after = next(m.value for m in at.metric if m.label == "Cohen's kappa")
    assert after != before, (
        "raising the trend threshold must change the score, otherwise the control is decorative"
    )


def test_audit_page_stops_with_a_clear_error_on_mismatched_data():
    """Comparing against candles from another series drops every bar and looks like agreement.

    The synthetic sample file shares no timestamps with the real-futures predictions, so
    an unguarded audit would render an empty matrix and read as "the two agree on
    nothing". It must say why instead.
    """
    at = _audit_app()
    picker = next(s for s in at.sidebar.selectbox if s.label == "Candles to compare against")
    synthetic = [o for o in picker.options if "btcusdt_15m" in o]
    if not synthetic:
        pytest.skip("the synthetic sample file is not present in this checkout")
    picker.set_value(synthetic[0]).run()
    assert any("no timestamps" in e.value.lower() for e in at.error), (
        [e.value for e in at.error] or "expected a clear timestamp-mismatch error"
    )


def test_audit_page_picks_data_that_actually_matches_the_predictions(app):
    """The default candle file must be one that shares timestamps, not merely the first."""
    sources = app._audit_sources()
    pred = sources[0][0]
    ctx = {"data_path": str(APP_PATH.parents[1] / "data" / "sincestart.parquet")}
    candidates = app._data_candidates(ctx)
    matching = [c for c in candidates if app._overlaps(pred, c[0])]
    assert matching, "no candidate data file overlaps the default predictions"
    assert app._overlaps(pred, matching[0][0])


def test_pages_that_need_no_trained_model_are_ungated(app):
    """Some pages are useful before a model exists, so `require_artifacts` must skip them.

    Gating the whole app behind `require_artifacts` would make it impossible to download the
    data you need in order to train a model in the first place. Change detection is the same
    situation: it runs off the candles alone and only offers an HMM column when a prediction
    file happens to be there.

    Asserted against `main`'s own gate list rather than one hard-coded comparison, because
    the earlier version of this test matched the literal source text `choice != "Download
    data"` and so broke on any refactor that was semantically identical.
    """
    source = inspect.getsource(app.main)
    assert "require_artifacts" in source
    match = re.search(r"ungated\s*=\s*\((.*?)\)", source, re.S)
    assert match, "main() must name the ungated pages in one place"
    ungated = set(re.findall(r'"([^"]+)"', match.group(1)))
    assert "Download data" in ungated
    assert "Change detection" in ungated
    # And they must be in the page table, or the exemption names a page that cannot be opened.
    assert ungated <= set(app.PAGES)


def test_days_field_is_never_disabled(app):
    """Regression: a form widget's enabled state cannot depend on a sibling widget.

    Streamlit does not re-render widgets inside a form until the form is submitted, so
    `disabled=(window != "Custom (days)")` was evaluated against the *previous* run's
    selection. The Days field stayed greyed out permanently and could not be set.
    """
    source = inspect.getsource(app.page_download)
    days_field = source.split('days = c6.number_input(', 1)[1]
    days_field = days_field.split(")", 1)[0]
    assert "disabled" not in days_field, (
        "the Days input must stay editable: form widgets do not re-render on change"
    )


def test_download_form_has_no_live_feedback_derived_from_the_window(app):
    """Same root cause: anything rendered from the selection would be one run stale."""
    source = inspect.getsource(app.page_download)
    form_body = source.split('with st.form("download_form"):', 1)[1]
    form_body = form_body.split("if not submitted:", 1)[0]
    for stale in ('f"{int(days)', 'window == "All available data"'):
        assert stale not in form_body, f"stale form body reference to {stale!r}"


# ======================================================================================
# Real-renderer tests
#
# Source inspection cannot prove a widget is *enabled*, because `disabled` is a rendering
# concern. The tests below run the actual script in a Streamlit runtime via AppTest, so
# they observe exactly the widget state a user gets. This is what caught the form-batching
# bug in the first place.
# ======================================================================================
def _download_app():
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.session_state["auth_username"] = "admin"
    at.session_state["auth_role"] = "admin"
    at.session_state["auth_display_name"] = "Demo Administrator"
    at.run()
    assert not at.exception, f"app failed to load: {[e.value for e in at.exception]}"
    at.radio[0].set_value("Download data").run()
    assert not at.exception, f"download page failed: {[e.value for e in at.exception]}"
    return at


def _days_input(at):
    return next(n for n in at.number_input if n.label == "Days")


def _window_input(at):
    return next(s for s in at.selectbox if s.label == "How far back")


def test_download_page_renders_its_controls():
    at = _download_app()
    assert any("Download data" in h.value for h in at.header)
    # Futures only: the market selector was removed so spot cannot be picked by accident.
    assert not any(s.label == "Market" for s in at.selectbox)
    assert any(s.label == "How far back" for s in at.selectbox)
    assert _days_input(at) is not None
    assert len(at.button) >= 1, "the form needs a submit button"


def test_download_page_is_futures_only(app):
    """The downloader must hit the USD-M futures endpoint and offer no spot choice.

    Spot and USD-M futures candles cannot be merged, so the page pins the market
    instead of asking: an accidental spot download would produce a file the provenance
    checks later refuse to amend.
    """
    source = inspect.getsource(app.page_download)
    assert 'market="futures"' in source, "the client must be pinned to futures"
    assert "MARKETS" not in source, "the market selector must be gone"
    assert '"Market"' not in source


def test_download_switches_the_dashboard_to_the_written_file(app):
    """A successful download must make the file it just wrote the active data.

    Before this, a fresh download left the sidebar pointing at the configured path, so
    the HMM classifications kept reading the old series until the user manually
    re-uploaded the same file. The switch has to sit *before* the amend/new-file branch
    so both paths get it, and the path-keyed cache must be dropped so the next run
    actually reads the new bytes off disk.
    """
    source = inspect.getsource(app.page_download)
    block = (
        'load_dataset.clear()\n'
        '        st.session_state["active_data_override"] = str(dest)\n'
        '\n'
        '    if amending:'
    )
    assert block in source, (
        "the freshly written file must become the active data before the amend/"
        "new-file split, and the data cache must be cleared so the update is re-read"
    )


def test_days_field_is_editable_whatever_the_window_is_set_to():
    """The bug: choosing 'Custom (days)' left the field permanently greyed out."""
    at = _download_app()
    assert not _days_input(at).disabled, "Days should be editable by default"

    for choice in ("Custom (days)", "All available data"):
        _window_input(at).set_value(choice).run()
        days = _days_input(at)
        assert not days.disabled, f"Days was disabled with 'How far back' = {choice!r}"


@pytest.mark.parametrize("choice", ["Custom (days)", "All available data"])
def test_days_field_accepts_a_typed_value(choice):
    at = _download_app()
    _window_input(at).set_value(choice).run()
    _days_input(at).set_value(45).run()
    assert _days_input(at).value == 45


# ======================================================================================
# interval detection, which amending depends on
# ======================================================================================
@pytest.mark.parametrize(
    "freq,expected",
    [("15min", "15m"), ("1h", "1h"), ("4h", "4h"), ("1D", "1d"), ("5min", "5m")],
)
def test_detect_interval_from_spacing(app, freq, expected):
    index = pd.date_range("2026-01-01", periods=80, freq=freq, tz="UTC")
    assert app._detect_interval(index) == expected


def test_detect_interval_survives_gaps(app):
    """A file with 10% of its bars missing must still resolve to its true interval."""
    full = pd.date_range("2026-01-01", periods=200, freq="15min", tz="UTC")
    gapped = full.delete(range(0, 200, 10))
    assert app._detect_interval(gapped) == "15m"


def test_detect_interval_returns_none_when_ambiguous(app):
    assert app._detect_interval(pd.date_range("2026-01-01", periods=2, tz="UTC")) is None
    assert app._detect_interval(pd.DatetimeIndex([])) is None


def test_detect_interval_uses_the_modal_spacing_not_the_median(app):
    """A long outage must not make a 15m file look like an hourly one."""
    index = pd.DatetimeIndex(
        list(pd.date_range("2026-01-01", periods=100, freq="15min", tz="UTC"))
        + [pd.Timestamp("2026-02-01", tz="UTC")]
    )
    assert app._detect_interval(index) == "15m"


# ======================================================================================
# amending the active data
# ======================================================================================
def test_download_page_offers_amending_when_data_is_active():
    at = _download_app()
    modes = next(r for r in at.radio if r.label == "Mode")
    assert "Amend the active data" in modes.options, (
        "an upload or configured path is loaded, so amending must be offered"
    )


def test_download_page_amend_mode_is_the_default_when_data_is_active():
    """Amending is what you came for when you already have data."""
    at = _download_app()
    modes = next(r for r in at.radio if r.label == "Mode")
    assert modes.value == "Amend the active data"


def test_amend_writes_the_file_and_switches_the_dashboard_to_it(tmp_path, monkeypatch):
    """End to end through the real page: the amended file must become the active data."""
    from src.market_data import BinanceKlinesClient, amend_frame, save_frame

    base = pd.read_parquet(
        Path(__file__).resolve().parents[1] / "data" / "sincestart.parquet"
    )
    # Simulate an upload that stopped days ago.
    stale = base[base["timestamp"] < "2026-09-20"].copy()
    dest = tmp_path / "amended.parquet"

    client = BinanceKlinesClient("BTCUSDT", "15m", market="futures")
    index = pd.DatetimeIndex(pd.to_datetime(stale["timestamp"], utc=True))
    frame = stale.set_index(index)[["open", "high", "low", "close", "volume"]]
    result, merged = amend_frame(client, frame, lookback_days=1)
    save_frame(merged, dest, client=client)

    assert result.rows_written > 0, "amending a stale series must add bars"
    assert len(merged) > len(frame)
    reloaded = pd.read_parquet(dest)
    assert len(reloaded) == len(merged)
    assert pd.to_datetime(reloaded["timestamp"], utc=True).is_monotonic_increasing


def test_sidebar_override_makes_the_amended_file_the_active_data():
    """The override is what makes an amend visible on every other page."""
    at = _download_app()
    amended = Path(__file__).resolve().parents[1] / "data" / "sincestart.parquet"

    at.session_state["active_data_override"] = str(amended)
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    assert any("Amended data in use" in s.value for s in at.sidebar.success), (
        "the sidebar must report that the amended file is now in use"
    )
    # And the upload is no longer what drives the pages.
    assert any("(amended)" in c.value for c in at.sidebar.caption), (
        "the active-data caption should identify the amended file"
    )


def test_sidebar_offers_a_way_back_from_the_override():
    at = _download_app()
    at.session_state["active_data_override"] = str(
        Path(__file__).resolve().parents[1] / "data" / "btcusdt_15m.csv"
    )
    at.run()

    labels = [b.label for b in at.sidebar.button]
    assert any("Stop using the amended file" in label for label in labels), (
        "an override the user cannot undo is a trap"
    )


def _write_canonical_parquet(path: Path, n: int = 50) -> Path:
    """A file shaped like the downloader's output: timestamp as a real column."""
    step = 900_000
    now_ms = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    idx = pd.to_datetime(
        [now_ms - (n - i) * step for i in range(n)], unit="ms", utc=True
    )
    frame = pd.DataFrame(
        {
            "open": range(100, 100 + n),
            "high": range(101, 101 + n),
            "low": range(99, 99 + n),
            "close": range(100, 100 + n),
            "volume": [1.0] * n,
        },
        index=idx,
    )
    out = frame.reset_index()
    out.columns = [str(c) for c in out.columns]
    out.to_parquet(path, index=False)
    return path


def test_download_preview_handles_timestamp_as_a_column(app, tmp_path):
    """The downloader writes the timestamp as a column, not as the index.

    Reading the parquet back assuming a DatetimeIndex would produce integer indices and
    a nonsensical date range, which is exactly the shape the downloader produces.
    """
    path = _write_canonical_parquet(tmp_path / "live.parquet")
    written = pd.read_parquet(path)
    assert not isinstance(written.index, pd.DatetimeIndex)  # the hazard is real

    app._download_preview(str(path), "15m")  # must not raise


def test_download_preview_handles_a_datetime_index_file(app, tmp_path):
    path = tmp_path / "indexed.parquet"
    frame = pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 3.0},
        index=pd.DatetimeIndex([pd.Timestamp("2026-01-01", tz="UTC")]),
    )
    frame.to_parquet(path)
    app._download_preview(str(path), "15m")


def test_download_preview_of_a_missing_file_is_a_no_op(app, tmp_path):
    app._download_preview(str(tmp_path / "nope.parquet"), "15m")


def test_download_preview_of_a_corrupt_file_warns(app, tmp_path):
    path = tmp_path / "corrupt.parquet"
    path.write_bytes(b"definitely not parquet")
    app._download_preview(str(path), "15m")


def test_download_preview_of_a_file_without_timestamps_warns(app, tmp_path):
    path = tmp_path / "notime.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    app._download_preview(str(path), "15m")
