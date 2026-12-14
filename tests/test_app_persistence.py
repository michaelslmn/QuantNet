"""Smoke tests for the Regime persistence page.

Same approach as ``test_app_change_detection.py``: run the real script through
``AppTest`` so a page that references a column the models do not produce, or raises on
the default settings, fails here instead of in front of a user. The expensive part is
the walk-forward fit over real candles, so the module-scoped fixture does it once and
every later test reuses the rendered page.
"""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PAGE = "Regime persistence"


def _open_page() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    assert not at.exception, at.exception
    at.sidebar.radio[0].set_value(PAGE).run()
    return at


@pytest.fixture(scope="module")
def persistence_page() -> AppTest:
    at = _open_page()
    assert not at.exception, at.exception
    return at


def test_page_renders_without_raising(persistence_page):
    at = persistence_page
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    labels = [m.label for m in at.metric]
    assert "Current regime" in labels
    assert "Regime age" in labels
    assert "E[remaining]" in labels


def test_persistence_tables_are_shown(persistence_page):
    at = persistence_page
    # survival table + remaining-duration table + next-regime table + metrics tables
    assert len(at.dataframe) >= 4
    header_text = " ".join(str(m.value) for m in at.metric)
    assert "bars" in header_text


def test_walk_forward_metrics_present(persistence_page):
    at = persistence_page
    # The metric selectbox and the evaluation chart only render when the walk-forward
    # evaluation produced values for at least one model/horizon.
    selects = [s.label for s in at.selectbox]
    assert "Metric" in selects
    assert any("walk-forward" in c.value.lower() or "refit every" in c.value.lower()
               for c in at.caption)


def test_ablation_multiselect_defaults(persistence_page):
    at = persistence_page
    multi = [m for m in at.sidebar.multiselect if m.label == "NH variants to evaluate"]
    assert multi, "ablation multiselect missing"
    assert set(multi[0].value) == {"NH base (no CPD)", "NH +both"}


def test_rerun_with_different_metric_is_cached(persistence_page):
    at = persistence_page
    metric_box = [s for s in at.selectbox if s.label == "Metric"][0]
    metric_box.set_value("roc_auc").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    # cached bundle: the page re-renders without refitting or erroring
    assert "Metric" in [s.label for s in at.selectbox]


def test_research_only_disclaimer(persistence_page):
    at = persistence_page
    text = " ".join(str(c.value) for c in at.caption)
    assert "not trade signals" in text.lower() or "research only" in text.lower()
