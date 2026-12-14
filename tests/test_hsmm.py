from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.hsmm import (
    BaseHSMM,
    EmpiricalDuration,
    HSMM,
    HSMMConfig,
    NegativeBinomialDuration,
    NonHomogeneousHSMM,
    NHSMMConfig,
    PersistenceEvaluator,
    PoissonDuration,
    WalkForwardConfig,
    clamp_prob,
    compute_persistence_targets,
    compute_regime_age,
    evaluate_persistence,
    expected_remaining_duration,
    extract_regime_segments,
    fit_duration_distribution,
    isfinite_array,
    survival_probability,
)

STATES = ["BULL", "BEAR", "SIDEWAYS", "LOW_VOL"]
HORIZONS = [1, 4, 8, 12, 24, 48, 96]
FEAT_NAMES = (
    "standardized_return",
    "realized_vol",
    "momentum",
    "trend_strength",
    "hmm_confidence",
    "cusum_score",
    "bocpd_probability",
)


def _synthetic_regimes(n: int = 4000, seed: int = 7) -> list[str]:
    rng = np.random.default_rng(seed)
    regs: list[str] = []
    i = 0
    while i < n:
        length = int(rng.integers(3, 40))
        state = STATES[int(rng.integers(0, 4))]
        regs.extend([state] * length)
        i += length
    return regs[:n]


def _synthetic_features(n: int, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {name: rng.standard_normal(n) for name in FEAT_NAMES}


# --- duration distributions -------------------------------------------------


def test_negative_binomial_fits_and_is_valid():
    rng = np.random.default_rng(0)
    durs = rng.negative_binomial(4, 0.2, size=500) + 1
    dm = fit_duration_distribution(list(durs), "negative_binomial", 288)
    assert isinstance(dm, NegativeBinomialDuration)
    assert dm.expected() > 0
    s0 = dm.survival(0)
    s10 = dm.survival(10)
    s100 = dm.survival(100)
    assert 1.0 >= s0 >= s10 >= s100 >= 0.0


def test_duration_kinds_and_monotone_survival():
    durs = list(np.arange(1, 60))
    for kind in ("negative_binomial", "poisson", "empirical"):
        dm = fit_duration_distribution(durs, kind, 288)
        surv = [dm.survival(d) for d in range(0, 120)]
        assert all(surv[i] >= surv[i + 1] - 1e-12 for i in range(len(surv) - 1)), kind
        assert dm.expected() > 0


def test_negative_binomial_support_starts_at_one():
    # Regression: the fitted NB used scipy's {0,1,...} support directly, putting
    # up to ~28% mass on the impossible duration d=0. Durations are >= 1 by
    # definition (the synthetic generator draws nbinom+1), so D = 1 + NB(n, p).
    rng = np.random.default_rng(3)
    durs = rng.negative_binomial(8, 0.3, size=2000) + 1
    dm = fit_duration_distribution(list(durs), "negative_binomial", 288)
    assert isinstance(dm, NegativeBinomialDuration)
    assert dm.pmf(0) == 0.0
    assert dm.survival(0) == 1.0
    # moment-matched shifted fit recovers E[D] = 1 + n(1-p)/p = 19.667
    assert dm.expected() == pytest.approx(1.0 + 8.0 * 0.7 / 0.3, rel=0.05)
    assert sum(dm.pmf(d) for d in range(0, 500)) == pytest.approx(1.0, abs=1e-6)
    surv = [dm.survival(d) for d in range(0, 300)]
    assert all(surv[i] >= surv[i + 1] - 1e-12 for i in range(len(surv) - 1))
    d2 = NegativeBinomialDuration.from_dict(dm.to_dict())
    assert d2.pmf(0) == 0.0
    assert abs(dm.survival(20) - d2.survival(20)) < 1e-12


def test_poisson_duration_support_starts_at_one():
    dm = fit_duration_distribution([3, 4, 5, 6], "poisson", 128)
    assert dm.pmf(0) == 0.0
    assert dm.survival(0) == 1.0
    assert dm.expected() == pytest.approx(4.5, rel=1e-9)


def test_duration_edge_cases_empty_and_degenerate():
    dm = fit_duration_distribution([], "negative_binomial", 128)
    assert dm.expected() > 0
    dm2 = fit_duration_distribution([5], "negative_binomial", 128)
    assert np.isfinite(dm2.expected())
    zero_var = fit_duration_distribution([7] * 50, "negative_binomial", 128)
    assert np.isfinite(zero_var.expected())


def test_duration_roundtrip():
    dm = fit_duration_distribution(list(range(1, 40)), "negative_binomial", 128)
    d2 = NegativeBinomialDuration.from_dict(dm.to_dict())
    assert abs(dm.survival(10) - d2.survival(10)) < 1e-12
    emp = fit_duration_distribution(list(range(1, 40)), "empirical", 128)
    e2 = EmpiricalDuration.from_dict(emp.to_dict())
    assert abs(emp.pmf(5) - e2.pmf(5)) < 1e-12


# --- segments / age / survival helpers --------------------------------------


def test_extract_regime_segments():
    regs = ["BULL"] * 3 + ["BEAR"] * 2 + ["BULL"]
    segs = extract_regime_segments(regs, STATES)
    assert [s.state for s in segs] == ["BULL", "BEAR", "BULL"]
    assert [s.length for s in segs] == [3, 2, 1]
    assert segs[1].start_idx == 3 and segs[1].end_idx == 4
    assert extract_regime_segments([], STATES) == []


def test_compute_regime_age():
    regs = ["A", "A", "B", "A", "A", "A"]
    assert compute_regime_age(regs, 5) == 3
    assert compute_regime_age(regs, 2) == 1
    assert compute_regime_age(regs, 0) == 1
    assert compute_regime_age([], 0) == 0


def test_survival_probability_conditional_on_age():
    surv = {s: np.array([1.0, 0.9, 0.7, 0.4, 0.1, 0.0]) for s in STATES}
    p_age0 = survival_probability(surv, "BULL", 0, 2, 5)
    p_age2 = survival_probability(surv, "BULL", 2, 2, 5)
    assert p_age0 == pytest.approx(0.7 / 1.0)
    assert p_age2 == pytest.approx(0.1 / 0.7)
    assert p_age2 < p_age0
    assert survival_probability(surv, "BULL", 5, 1, 5) == 0.0


def test_expected_remaining_duration_decreases_with_age():
    surv = {s: np.exp(-0.2 * np.arange(0, 100)) for s in STATES}
    r0 = expected_remaining_duration(surv, "BULL", 0, 99)
    r5 = expected_remaining_duration(surv, "BULL", 5, 99)
    assert r0 > r5 >= 0.0


def test_clamp_prob_and_isfinite():
    assert clamp_prob(0.0) > 0
    assert clamp_prob(1.0) < 1
    assert 0 <= clamp_prob(-5) <= 1
    assert isfinite_array(np.array([1.0, 2.0]))
    assert not isfinite_array(np.array([1.0, np.nan]))


# --- HSMM -------------------------------------------------------------------


def test_hsmm_fit_and_persistence_shape():
    regs = _synthetic_regimes()
    m = HSMM().fit(regs)
    out = m.predict_persistence(regs)
    assert out["current_regime"] == regs[-1]
    assert out["current_regime_age_bars"] == compute_regime_age(regs, len(regs) - 1)
    for k in HORIZONS:
        assert 0.0 <= out[f"hsmm_survival_{k}"] <= 1.0
    for lbl in ("1h", "3h", "6h", "12h", "24h"):
        assert 0.0 <= out[f"hsmm_end_before_{lbl}"] <= 1.0
    surv = [out[f"hsmm_survival_{k}"] for k in HORIZONS]
    assert all(surv[i] >= surv[i + 1] - 1e-12 for i in range(len(surv) - 1))


def test_hsmm_age_lowers_survival():
    regs = ["BULL"] * 60 + ["BEAR"] * 60
    m = HSMM().fit(regs)
    young = m.predict_persistence(regs, idx=5)
    old = m.predict_persistence(regs, idx=50)
    assert old["hsmm_survival_24"] < young["hsmm_survival_24"]


def test_hsmm_remaining_duration_keys_and_median():
    regs = _synthetic_regimes()
    m = HSMM().fit(regs)
    out = m.predict_remaining_duration(regs, idx=10)
    assert out["hsmm_expected_remaining_bars"] >= 0
    assert out["hsmm_median_remaining_bars"] >= 1
    assert out["hsmm_median_remaining_bars"] <= HSMMConfig().max_duration_bars


def test_hsmm_next_regime_sums_to_one():
    regs = _synthetic_regimes()
    m = HSMM().fit(regs)
    nxt = m.predict_next_regime(regs)
    total = sum(v for k, v in nxt.items() if k.startswith("hsmm_next_"))
    assert total == pytest.approx(1.0, abs=1e-9)
    assert all(v >= 0 for v in nxt.values())


def test_hsmm_save_load_roundtrip(tmp_path):
    regs = _synthetic_regimes(1200)
    m = HSMM().fit(regs)
    p = tmp_path / "hsmm.json"
    m.save(p)
    m2 = HSMM()
    m2.load(p)
    a = m.predict_persistence(regs, idx=500)
    b = m2.predict_persistence(regs, idx=500)
    for k in HORIZONS:
        assert a[f"hsmm_survival_{k}"] == pytest.approx(b[f"hsmm_survival_{k}"], abs=1e-12)


def test_hsmm_monotone_config_validation():
    cfg = HSMMConfig(max_duration_bars=48)
    m = HSMM(config=cfg).fit(_synthetic_regimes(800))
    out = m.predict_persistence(_synthetic_regimes(800))
    assert out["hsmm_survival_96"] == 0.0 or out["hsmm_survival_96"] <= out["hsmm_survival_48"]


# --- NonHomogeneousHSMM -----------------------------------------------------


def test_nhsmm_fit_predict_shapes_and_ranges():
    regs = _synthetic_regimes()
    feats = _synthetic_features(len(regs))
    m = NonHomogeneousHSMM().fit(regs, feats)
    assert m.fitted
    out = m.predict_persistence(regs, idx=len(regs) - 1, features=feats)
    for k in HORIZONS:
        assert 0.0 <= out[f"nhsmm_survival_{k}"] <= 1.0
    surv = [out[f"nhsmm_survival_{k}"] for k in HORIZONS]
    assert all(surv[i] >= surv[i + 1] - 1e-12 for i in range(len(surv) - 1))
    nxt = m.predict_next_regime(regs, features=feats)
    total = sum(v for k, v in nxt.items() if k.startswith("nhsmm_next_"))
    assert total == pytest.approx(1.0, abs=1e-6)


def test_nhsmm_fallback_to_hsmm_when_not_fitted():
    regs = _synthetic_regimes(300)
    m = NonHomogeneousHSMM()
    out = m.predict_persistence(regs, features={})
    assert "hsmm_survival_24" in out
    nxt = m.predict_next_regime(regs)
    assert "nhsmm_next_bull_prob" in nxt or "hsmm_next_bull_prob" in nxt


def test_nhsmm_nonfinite_feature_raises():
    regs = _synthetic_regimes(300)
    feats = _synthetic_features(len(regs))
    feats["realized_vol"][10] = np.nan
    with pytest.raises(ValueError, match="realized_vol"):
        NonHomogeneousHSMM().fit(regs, feats)


def test_nhsmm_save_load_roundtrip(tmp_path):
    regs = _synthetic_regimes(2000)
    feats = _synthetic_features(len(regs))
    m = NonHomogeneousHSMM().fit(regs, feats)
    p = tmp_path / "nh.json"
    m.save(p)
    m2 = NonHomogeneousHSMM()
    m2.load(p)
    a = m.predict_persistence(regs, idx=1000, features=feats)
    b = m2.predict_persistence(regs, idx=1000, features=feats)
    assert a["nhsmm_survival_24"] == pytest.approx(b["nhsmm_survival_24"], abs=1e-12)


def test_nhsmm_covariates_change_prediction():
    regs = _synthetic_regimes(2000)
    feats_a = _synthetic_features(len(regs), seed=1)
    feats_b = {k: v + 3.0 for k, v in feats_a.items()}
    m = NonHomogeneousHSMM().fit(regs, feats_a)
    a = m.predict_persistence(regs, idx=1500, features=feats_a)
    b = m.predict_persistence(regs, idx=1500, features=feats_b)
    assert a["nhsmm_survival_24"] != b["nhsmm_survival_24"]


# --- persistence targets / evaluation ---------------------------------------


def test_persistence_targets_values():
    regs = ["A"] * 10 + ["B"] * 10
    df = compute_persistence_targets(regs, [1, 4])
    assert df["y_1"].iloc[0] == 1.0
    assert df["y_1"].iloc[9] == 0.0
    assert df["y_1"].iloc[10] == 1.0
    assert np.isnan(df["y_1"].iloc[-1])
    assert df["y_4"].iloc[5] == 1.0
    assert np.isnan(df["y_4"].iloc[-4])


def test_evaluate_persistence_perfect_and_random():
    y = np.array([0, 1, 0, 1, 0, 1, 1, 0] * 20, dtype=float)
    perfect = evaluate_persistence(y, y.copy())
    assert perfect["brier"] < 1e-12
    assert perfect["log_loss"] < 1e-6
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["accuracy"] == 1.0
    random = evaluate_persistence(y, np.full_like(y, 0.5))
    assert random["brier"] == pytest.approx(0.25)
    assert 0 <= random["ece"] <= 1


def test_evaluate_persistence_all_one_class_and_nan():
    y = np.ones(50)
    p = np.full(50, 0.7)
    m = evaluate_persistence(y, p)
    assert np.isnan(m["roc_auc"])
    assert m["brier"] == pytest.approx(0.09, abs=1e-9)
    empty = evaluate_persistence(np.full(5, np.nan), np.full(5, 0.7))
    assert empty == {}
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_persistence(np.zeros(5), np.zeros(6))


def test_persistence_evaluator_walk_forward_smoke():
    regs = _synthetic_regimes(3000)
    factory = lambda train, train_feats=None: HSMM().fit(train)
    ev = PersistenceEvaluator()
    result = ev.evaluate(regs, model_factory=factory)
    metrics = result["metrics"]
    preds = result["predictions"]
    assert len(preds) == 3000
    for k in ("1", "24", "96"):
        assert k in metrics
        assert "brier" in metrics[k]
        assert np.isfinite(metrics[k]["brier"])
    tested = preds[preds["is_test"]]
    assert len(tested) > 10
    assert tested["persistence_24"].notna().all()


def test_persistence_evaluator_nhsmm_walk_forward():
    regs = _synthetic_regimes(2500)
    feats = _synthetic_features(len(regs))
    ev = PersistenceEvaluator(
        walk_forward=WalkForwardConfig(train_window_bars=800, test_stride=96, retrain_frequency=288)
    )

    def factory(train, train_feats=None):
        return NonHomogeneousHSMM().fit(train, train_feats or {})

    result = ev.evaluate(regs, features=feats, model_factory=factory)
    m24 = result["metrics"]["24"]
    assert "brier" in m24 and np.isfinite(m24["brier"])
    tested = result["predictions"][result["predictions"]["is_test"]]
    assert tested["persistence_24"].notna().all()


class _AnchorProbe(BaseHSMM):
    """Stub: survival encodes the regime at the anchor idx, and records call views."""

    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def fit(self, regimes, features=None):
        return self

    def predict_persistence(self, regimes, idx=None, horizons=None, features=None):
        regimes = list(regimes)
        idx = len(regimes) - 1 if idx is None else idx
        self.calls.append((len(regimes), idx))
        out = {"current_regime": regimes[idx]}
        for k in (horizons or HORIZONS):
            out[f"hsmm_survival_{k}"] = 1.0 if regimes[idx] == "BULL" else 0.0
        return out


def test_persistence_evaluator_anchor_alignment():
    # Boundaries: 1500 (SIDEWAYS->BULL, sensitivity to the old t/t-1 layout where
    # test rows were 1500+12m) and 1559/1595/... (BULL<->BEAR every 36 bars,
    # sensitivity to the fixed layout where test rows are 1499+12m; 36 % 12 == 0).
    regs = ["SIDEWAYS"] * 1500 + ["BULL"] * 59
    block = ["BEAR"] * 36 + ["BULL"] * 36
    while len(regs) < 3000:
        regs.extend(block)
    regs = regs[:3000]
    probe = _AnchorProbe()
    ev = PersistenceEvaluator(
        walk_forward=WalkForwardConfig(train_window_bars=1500, test_stride=12, retrain_frequency=96)
    )
    result = ev.evaluate(regs, model_factory=lambda train, train_feats=None: probe)
    preds = result["predictions"]
    test_rows = preds.index[preds["is_test"]]
    switch_rows = [i for i in test_rows if regs[i] != regs[i - 1]]
    assert len(switch_rows) >= 2, "test rows must include regime-switch bars"
    # A prediction stored at row i must describe regimes[i] (the anchor bar),
    # because y_k[i] is anchored at regimes[i] as well.
    for i in test_rows:
        expected = 1.0 if regs[i] == "BULL" else 0.0
        assert preds["persistence_1"].loc[i] == pytest.approx(expected), f"anchor mismatch at row {i}"
    # No view may extend past its anchor (prediction for i only sees data <= i).
    for view_len, idx in probe.calls:
        assert idx == view_len - 1


def test_persistence_evaluator_anchor_regression_bear_to_bull():
    # The bug this guards against: prediction computed at idx=t-1 was stored at
    # row t, so at a switch bar the metric paired the old regime's forecast
    # with the new regime's target. Boundary at 149 = 99 + 10*5 is a test row
    # under the fixed anchoring (store at idx = t-1).
    regs = ["SIDEWAYS"] * 100 + ["BEAR"] * 49 + ["BULL"] * 400
    probe = _AnchorProbe()
    ev = PersistenceEvaluator(
        walk_forward=WalkForwardConfig(train_window_bars=100, test_stride=10, retrain_frequency=40)
    )
    result = ev.evaluate(regs, model_factory=lambda train, train_feats=None: probe)
    preds = result["predictions"]
    test_rows = sorted(preds.index[preds["is_test"]])
    assert 149 in test_rows  # first BEAR->BULL boundary
    assert preds["persistence_24"].loc[149] == 1.0  # anchored at BULL, not BEAR


# --- leakage: future-data invariance ----------------------------------------


def test_future_data_invariance_hsmm():
    regs = _synthetic_regimes(3000)
    cutoff = 2000
    train = regs[:cutoff]
    m = HSMM().fit(train)
    m_extended = HSMM().fit(regs[: cutoff + 500])
    a = m.predict_persistence(regs[:cutoff], idx=cutoff - 1)
    b = m.predict_persistence(regs, idx=cutoff - 1)
    for k in HORIZONS:
        assert a[f"hsmm_survival_{k}"] == pytest.approx(b[f"hsmm_survival_{k}"], abs=1e-12)
    c = m_extended.predict_persistence(regs, idx=cutoff - 1)
    assert c["hsmm_survival_24"] == pytest.approx(
        m_extended.predict_persistence(regs[:cutoff], idx=cutoff - 1)["hsmm_survival_24"],
        abs=1e-12,
    )
    assert m.predict_persistence(regs[:cutoff], idx=cutoff - 1)["current_regime"] == regs[cutoff - 1]


def test_future_data_invariance_nhsmm():
    regs = _synthetic_regimes(3000)
    feats = _synthetic_features(len(regs))
    cutoff = 2000
    m = NonHomogeneousHSMM().fit(regs[:cutoff], {k: v[:cutoff] for k, v in feats.items()})
    a = m.predict_persistence(regs[:cutoff], idx=cutoff - 1, features={k: v[:cutoff] for k, v in feats.items()})
    full_feats = {k: np.concatenate([v[:cutoff], v[cutoff:] * 99.0]) for k, v in feats.items()}
    b = m.predict_persistence(regs[: cutoff + 500], idx=cutoff - 1, features=full_feats)
    for k in HORIZONS:
        assert a[f"nhsmm_survival_{k}"] == pytest.approx(b[f"nhsmm_survival_{k}"], abs=1e-12)
    assert m.predict_persistence(regs[:cutoff], idx=cutoff - 1, features={k: v[:cutoff] for k, v in feats.items()})[
        "current_regime"
    ] == regs[cutoff - 1]


def test_label_switching_guard_consistent_state_semantics():
    regs = _synthetic_regimes(2500)
    m = HSMM().fit(regs)
    out = m.predict_persistence(regs)
    assert out["current_regime"] in STATES
    nxt = m.predict_next_regime(regs)
    for s in STATES:
        assert f"hsmm_next_{s.lower()}_prob" in nxt


# --- numerical safety -------------------------------------------------------


def test_outputs_finite_for_extreme_ages_and_configs():
    regs = ["BULL"] * 500
    m = HSMM().fit(regs)
    out = m.predict_persistence(regs, idx=499)
    vals = [v for v in out.values() if isinstance(v, (int, float))]
    assert isfinite_array(np.array(vals, dtype=float))
    rem = m.predict_remaining_duration(regs, idx=499)
    assert isfinite_array(np.array(list(rem.values()), dtype=float))
    feats = _synthetic_features(len(regs))
    nh = NonHomogeneousHSMM().fit(regs, feats)
    o = nh.predict_persistence(regs, idx=499, features=feats)
    vals = [v for v in o.values() if isinstance(v, (int, float))]
    assert isfinite_array(np.array(vals, dtype=float))


def test_base_interface_is_abstract():
    base = BaseHSMM()
    for fn in ("fit", "predict_current", "predict_persistence", "predict_remaining_duration", "predict_next_regime"):
        with pytest.raises(NotImplementedError):
            getattr(base, fn)()


def test_nhsmm_implements_full_interface():
    regs = _synthetic_regimes(1200)
    feats = _synthetic_features(len(regs))
    m = NonHomogeneousHSMM().fit(regs, feats)
    cur = m.predict_current(regs, idx=len(regs) - 1, features=feats)
    assert cur["current_regime"] == regs[-1]
    rem = m.predict_remaining_duration(regs, idx=len(regs) - 1, features=feats)
    assert np.isfinite(rem["nhsmm_expected_remaining_bars"])
    assert 1 <= rem["nhsmm_median_remaining_bars"] <= NHSMMConfig().max_duration_bars
