"""Smoke tests for the Change detection page.

These run the real app script in-process through `st.testing.v1.AppTest`, which is the only
way to catch what unit tests cannot: a page that references a column the engine does not
produce, calls a widget with a parameter that no longer exists, or raises on the default
settings. Every earlier check of this page was done with a stubbed `streamlit` module, which
by construction cannot fail on any of that -- the stub swallows every call.

The expensive part is the detector run over real candles, so the window is kept short and the
app's own caching is left to do its job.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

streamlit = pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PAGE = "Change detection"


def _open_page() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception, at.exception
    # `st.radio` is a Selectbox proto under the hood but exposes no `.select()` alias, so it
    # has to be driven through `set_value` like any other selectbox.
    at.sidebar.radio[0].set_value(PAGE).run()
    return at


@pytest.fixture(scope="module")
def change_page() -> AppTest:
    at = _open_page()
    assert not at.exception, at.exception
    return at


def test_page_renders_without_raising(change_page):
    # The headline guarantee: the default view of the page completes and shows the metrics
    # that only exist if the engine, the event extractor and the HMM join all worked.
    assert not change_page.exception
    labels = [m.label for m in change_page.metric]
    assert "Confirmed changes" in labels
    assert "Bars scored" in labels


def test_page_is_not_gated_behind_hmm_artifacts(change_page):
    # Change detection runs off the candles alone. If it were gated behind a trained HMM
    # bundle it would silently return early and render nothing, which is exactly the failure
    # this asserts against.
    assert not change_page.error, [e.value for e in change_page.error]
    assert any("not a backtest" in c.value.lower() for c in change_page.info)


def test_unvalidated_on_real_data_is_stated(change_page):
    warnings = [w.value for w in change_page.warning]
    assert any("not yet validated" in w for w in warnings), warnings


def test_no_pnl_claim(change_page):
    # The project has no trading layer; the page must not imply otherwise.
    assert any("NOT MEASURED" in i.value for i in change_page.info)


def test_charts_are_rendered(change_page):
    # Both detector charts go through `_detector_chart`, so an empty or wrong column would
    # show up as a missing chart rather than an exception. `st.altair_chart` is a
    # `VegaLiteChart` proto; `arrow_vega_lite_chart` is a different, deprecated element.
    assert len(change_page.get("vega_lite_chart")) >= 2


def test_switching_input_recomputes(change_page):
    # realized_vol takes a different code path: it needs the trailing-mean override or its
    # CUSUM accumulator ramps without bound.
    at = change_page
    boxes = [s for s in at.sidebar.selectbox if "Detector input" in (s.label or "")]
    assert boxes, [s.label for s in at.sidebar.selectbox]
    scored_before = [m for m in at.metric if m.label == "Bars scored"][0].value
    boxes[0].select("realized_vol").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    # Bars scored must not depend on which input is selected, so this is a sanity check that
    # the page recomputed rather than short-circuiting.
    scored_after = [m for m in at.metric if m.label == "Bars scored"][0].value
    assert scored_after == scored_before


def test_page_works_without_any_hmm_labels(change_page):
    # The page is ungated precisely so it works before a model exists, so the no-labels path
    # has to be a first-class case rather than an afterthought. `st.selectbox` returns the
    # chosen option, and "none" is the literal option value used to express it.
    at = change_page
    boxes = [s for s in at.sidebar.selectbox if "HMM labels" in (s.label or "")]
    assert boxes, [s.label for s in at.sidebar.selectbox]
    boxes[0].select("none").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert any("No HMM labels are attached" in c.value for c in at.caption)


def test_widening_the_window_changes_nothing_structural(change_page):
    # A wider window must still produce a complete page, not an error from a column that only
    # exists on some paths.
    at = change_page
    sliders = [s for s in at.sidebar.slider if s.label == "Candles to scan"]
    assert sliders, [s.label for s in at.sidebar.slider]
    sliders[0].set_value(1000).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_latest_change_is_reported(change_page):
    """The page must answer "what did you last detect", not just "how is the final bar".

    This is a regression test for a real usability bug. The per-bar inspector defaults to the
    last bar in the window, which is typically quiet, so the page reported
    `Status: none / Direction: none / CUSUM score: 0.00` while the very same window contained
    confirmed changes. Everything on screen read as though nothing had been detected.
    """
    at = change_page
    assert not at.exception, at.exception
    assert "Latest change" in [s.value for s in at.subheader]

    labels = [m.label for m in at.metric]
    assert "Last confirmed change" in labels, labels
    # The per-bar metrics are disambiguated from the latest-change ones, because two metrics
    # both called "Direction" on one screen is exactly the ambiguity that caused the bug.
    assert "Direction (at bar)" in labels, labels
    assert "Direction (at bar)" != "Direction"

    confirmed = [m for m in at.metric if m.label == "Confirmed changes"][0].value
    if confirmed != "0":
        # With events present, the latest-change block must not read as an all-clear.
        last = [m for m in at.metric if m.label == "Last confirmed change"][0].value
        assert last and last != "None" and last != "nan", last
        ago = [m for m in at.metric if m.label == "Bars before window end"][0].value
        assert int(ago.replace(",", "")) >= 0


def test_latest_change_explains_an_empty_window(change_page):
    # With no confirmed change the block must say so *and* say the bars were still scored --
    # silence read as "nothing to report" rather than "nothing detected".
    at = _open_page()
    assert not at.exception, at.exception
    for slider_label, value in (
        ("Threshold h", 20.0),            # maximum CUSUM threshold
        ("Change probability threshold", 0.50),  # maximum BOCPD threshold
        ("Agreement window (bars)", 400),       # maximum agreement window
    ):
        control = [s for s in at.sidebar.slider if s.label == slider_label]
        assert control, [s.label for s in at.sidebar.slider]
        control[0].set_value(value)
    at.run()
    assert not at.exception, at.exception
    assert [m for m in at.metric if m.label == "Confirmed changes"][0].value == "0"
    messages = " ".join(i.value for i in at.info)
    assert "No confirmed change" in messages, messages
    # "A quiet detector is not the same as a stable market" is the point of the message.
    assert "quiet detector is not" in messages, messages


def test_each_detector_reports_its_own_verdict(change_page):
    """CUSUM and BOCPD must each be able to answer on their own.

    The combined "confirmed" count is a joint verdict, and it hides which of the two is
    driving a window. The request behind this was to see what each detector thinks, the way
    the HMM page shows a regime, so each verdict needs its own label, threshold and
    last-fired time rather than being folded into one number.
    """
    at = change_page
    assert not at.exception, at.exception
    assert "What each detector thinks" in [s.value for s in at.subheader]

    labels = [m.label for m in at.metric]
    # Distinct labels: two metrics both called "Verdict" on one screen is the same ambiguity
    # that made the earlier "Direction" pair misleading.
    assert "CUSUM verdict at latest bar" in labels, labels
    assert "BOCPD verdict at latest bar" in labels, labels
    assert len(set(labels)) == len(labels), f"duplicate metric labels: {labels}"

    # Each verdict must be one of the two states, and the strip must exist so disagreement
    # is visible rather than inferred from two differently-scaled line charts.
    for label in ("CUSUM verdict at latest bar", "BOCPD verdict at latest bar"):
        value = [m for m in at.metric if m.label == label][0].value
        assert value in {"CHANGE", "clear"}, f"{label} = {value!r}"
    assert len(at.get("vega_lite_chart")) >= 3


def test_detector_agreement_is_reported_as_a_count(change_page):
    """The last-bar verdict is almost always `clear` for both, so the window-wide
    disagreement count is the number that carries information. It has to be stated in text,
    not left to be counted off the strip."""
    at = change_page
    body = " ".join(m.value for m in at.markdown) + " " + " ".join(
        c.value for c in at.caption
    )
    assert "disagreed on" in body, body[:500]
    # The breakdown table: four mutually exclusive combinations that must sum to the window.
    tables = [df.value for df in at.dataframe]
    combo = next((t for t in tables if "combination" in t.columns), None)
    assert combo is not None, [list(t.columns) for t in tables]
    assert set(combo["combination"]) == {
        "both fired (same bar)", "CUSUM only", "BOCPD only", "neither fired",
    }
    assert int(combo["bars"].sum()) > 0


def test_per_detector_detection_times_are_listed(change_page):
    """The page must list the dates and times each detector fired, side by side.

    The confirmed-events table is one row per *conclusion*. Comparing what CUSUM and BOCPD
    each think on their own needs the raw firing times instead -- one row per flagged bar
    with a column per detector -- otherwise the comparison is done by eye against two
    differently-scaled charts.
    """
    at = change_page
    assert not at.exception, at.exception
    assert "Detector-by-detector detections" in [s.value for s in at.subheader]
    tables = [df.value for df in at.dataframe]
    detail = next((t for t in tables if "CUSUM fired" in t.columns), None)
    assert detail is not None, [list(t.columns) for t in tables]
    assert set(detail.columns) == {"timestamp", "CUSUM fired", "BOCPD fired",
                                   "status", "direction"}
    assert not detail.empty
    # Only the two states a detector can be in, and every flagged bar must carry a status.
    assert set(detail["CUSUM fired"]) <= {"yes", "no"}
    assert set(detail["BOCPD fired"]) <= {"yes", "no"}
    # Timestamps must parse, sorted ascending, and be unique bars (the index).
    times = pd.to_datetime(detail["timestamp"])
    assert times.is_monotonic_increasing
    assert times.is_unique


def _open_timeline() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception, at.exception
    at.sidebar.radio[0].set_value("Timeline (at a time)").run()
    assert not at.exception, at.exception
    return at


def _timeline_at(at: AppTest, ts) -> AppTest:
    controls = [x for x in at.datetime_input if "Date and time" in (x.label or "")]
    assert controls, [x.label for x in at.datetime_input]
    controls[0].set_value(ts).run()
    assert not at.exception, at.exception
    return at


def test_timeline_reports_each_detectors_verdict():
    """The Timeline page must expose CUSUM and BOCPD point-in-time verdicts next to the
    regime, cut at the same timestamp so the three readings are comparable."""
    at = _open_timeline()
    assert "Change detectors at that bar" in [s.value for s in at.subheader]
    labels = [m.label for m in at.metric]
    for expected in ("CUSUM", "BOCPD", "Joint status"):
        assert expected in labels, labels
    values = {m.label: m.value for m in at.metric}
    for detector in ("CUSUM", "BOCPD"):
        assert values[detector] in {"CHANGE", "clear"}, values[detector]


def test_timeline_verdicts_match_the_underlying_statistics():
    # The verdict metric must agree with the number printed under it: a change verdict needs
    # the score above its threshold. This catches a verdict column read from the wrong row or
    # a slice that ends on a different bar.
    at = _timeline_at(_open_timeline(), pd.Timestamp("2025-02-19 08:30:00", tz="UTC"))
    body = " ".join(m.value for m in at.markdown)
    metrics = {m.label: m.value for m in at.metric}
    bocpd_fired = metrics["BOCPD"] == "CHANGE"
    if "P(change) **" in body and " vs 0.05" in body:
        prob_text = body.split("P(change) **")[1].split("**")[0]
        prob = float(prob_text)
        assert (prob > 0.05) == bocpd_fired, f"{prob} vs fired={bocpd_fired}"


def test_timeline_position_uses_the_candle_index_not_the_regime_series():
    # A regression test for a real bug: the point-in-time slice position was computed from
    # the regime `series`, which `detect()` trims to the tail of the frame, so a timestamp
    # ~8,500 bars into a 10,000-bar window read as "Only 320 candles precede that timestamp"
    # and refused to produce a reading. The position has to come from the candle index the
    # slice actually uses.
    at = _timeline_at(_open_timeline(), pd.Timestamp("2025-02-05 05:45:00", tz="UTC"))
    assert not at.exception, at.exception
    messages = " ".join(w.value for w in at.warning)
    assert "Only 320 candles precede" not in messages, messages
    # The reading exists and names the most recent confirmed change at or before that bar.
    body = " ".join(m.value for m in at.markdown)
    assert "bars earlier" in body or "none in" in body, body[:500]


def test_timeline_duration_models_and_event_workspace_render():
    """The Timeline workspace must show the duration-model forecasts and the eight
    event-summary cards beside the detectors' verdicts, all at the queried bar."""
    at = _open_timeline()
    subs = [s.value for s in at.subheader]
    assert "Duration models at that bar" in subs, subs
    assert "Change events in this prefix" in subs, subs
    labels = [m.label for m in at.metric]
    for expected in (
        "Regime age", "E[remaining]", "Median remaining",
        "CUSUM events", "BOCPD events", "Confirmed by both", "Agreement rate",
        "CUSUM only", "BOCPD only", "Near match", "Median detection diff",
    ):
        assert expected in labels, labels


def test_timeline_session_controls_are_sidebar_only_and_leave_config_alone():
    """CUSUM preset, BOCPD threshold and matching window are session controls: picking a
    preset must change the reported session settings without writing anything to
    config/default.yaml."""
    config_path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    before = config_path.read_bytes()
    at = _open_timeline()
    presets = [s for s in at.sidebar.selectbox if (s.label or "") == "CUSUM preset"]
    assert presets, [s.label for s in at.sidebar.selectbox]
    assert presets[0].options == [
        "CUSTOM (from config)", "STRICT", "MEDIUM", "SENSITIVE",
    ], presets[0].options
    presets[0].set_value("SENSITIVE").run()
    assert not at.exception, at.exception
    captions = " ".join(c.value for c in at.caption)
    # SENSITIVE is h = 3.0 / k = 0.50 and the caption reports the effective session values.
    assert "CUSUM preset SENSITIVE" in captions, captions
    assert "h = 3" in captions, captions
    assert config_path.read_bytes() == before


def test_timeline_artifact_save_writes_six_files_and_keeps_config():
    """The save button writes the workspace artifacts into experiments/ under a
    candle-derived directory, and must leave config/default.yaml byte-identical.

    pelt_events.csv appears only when the PELT causal walk found breakpoints in
    this prefix; the timeline runs PELT by default, so the six-file set is the
    expected one.
    """
    import shutil

    config_path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    before = config_path.read_bytes()
    at = _open_timeline()
    buttons = [
        b for b in at.button if "Save workspace artifacts" in (b.label or "")
    ]
    assert buttons, [b.label for b in at.button]
    buttons[0].click().run()
    assert not at.exception, at.exception
    success = [s.value for s in at.success]
    assert success, "expected a success message after the save"
    target = Path(success[0].split("Saved to ")[1].split(". The session")[0])
    try:
        assert target.parent.name == "experiments", target
        assert target.name.startswith("timeline_change_detection_"), target
        files = {p.name for p in target.iterdir()}
        assert files == {
            "config.json", "cusum_events.csv", "bocpd_events.csv",
            "comparison.csv", "summary.json", "pelt_events.csv",
        }, files
        import json

        saved = json.loads((target / "config.json").read_text(encoding="utf-8"))
        assert saved["preset"] in {
            "CUSTOM", "STRICT", "MEDIUM", "SENSITIVE",
        }, saved["preset"]
        assert config_path.read_bytes() == before
    finally:
        shutil.rmtree(target, ignore_errors=True)


def test_pelt_section_prompts_before_first_run():
    """Until the user presses Run PELT the section explains itself and stays inert."""
    at = _open_page()
    assert not at.exception, at.exception
    infos = " ".join(i.value for i in at.info)
    assert "Press **Run PELT**" in infos, infos
    labels = [m.label for m in at.metric]
    assert "Breakpoints / events" not in labels, labels


def test_run_pelt_causal_smoke():
    """The default causal walk completes and renders diagnostics, tables and charts."""
    at = _open_page()
    buttons = [b for b in at.button if b.label == "Run PELT"]
    assert buttons, [b.label for b in at.button]
    buttons[0].click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    labels = [m.label for m in at.metric]
    for expected in (
        "Breakpoints / events", "Median segment length",
        "Runtime", "Evaluated bars", "Provisional events", "Confirmed events",
    ):
        assert expected in labels, labels
    bod = " ".join(b.value for b in at.markdown)
    assert "**Diagnostics**" in bod
    assert "**Segmentation**" in bod
    assert "Detector input" in bod
    assert len(at.dataframe) >= 2  # segmentation + events (and comparison/evaluations)


def test_run_pelt_offline_mode_is_retrospectively_labelled():
    at = _open_page()
    radios = [r for r in at.sidebar.radio if r.label == "Mode"]
    assert radios, [r.label for r in at.sidebar.radio]
    radios[0].set_value("offline").run()
    assert not at.exception, at.exception
    buttons = [b for b in at.button if b.label == "Run PELT"]
    buttons[0].click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    warnings = " ".join(w.value for w in at.warning)
    assert "retrospective" in warnings, warnings
    labels = [m.label for m in at.metric]
    for expected in ("Breakpoints / events", "Median segment length", "Runtime", "Evaluated bars"):
        assert expected in labels
    assert "Provisional events" not in labels  # offline has no event tracker
