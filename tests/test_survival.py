"""Tests for the survival models.

Correctness here is established two ways: against closed-form values that can be
checked by hand, and against ``lifelines`` where it is installed. The lifelines
comparison is the one that would catch a subtly wrong tie correction, which no
amount of internal consistency testing would reveal.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from dormite.survival import (
    cox_ph,
    kaplan_meier,
    logrank_test,
    schoenfeld_test,
)

# lifelines is an optional *reference* implementation, declared in the dev
# extras. Skipping is scoped to the tests that actually compare against it:
# applied at module level, a missing reference silently removed this file's
# library-only tests as well - the gradient check, the Kaplan-Meier interval
# check, Schoenfeld and log-rank - leaving a green suite that had not tested
# the survival module at all.
needs_lifelines = pytest.mark.skipif(
    importlib.util.find_spec("lifelines") is None,
    reason="lifelines is the cross-validation reference; install the dev extras",
)


@pytest.fixture
def cohort() -> pd.DataFrame:
    """A cohort with deliberate ties, censoring and two covariates."""
    rng = np.random.default_rng(20_251_219)
    n = 220
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.4, size=n).astype(float)
    # True log hazard: 0.8 * x1 - 0.5 * x2
    lp = 0.8 * x1 - 0.5 * x2
    u = rng.uniform(size=n)
    t_event = -np.log(u) / (0.05 * np.exp(lp))
    t_cens = rng.exponential(scale=18.0, size=n)
    time = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(int)
    # Round to whole months: this is what creates the ties that matter.
    time = np.maximum(np.round(time), 1.0)
    return pd.DataFrame({"x1": x1, "x2": x2, "time": time, "event": event})


# ------------------------------------------------------- Cox vs. lifelines


@needs_lifelines
@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_cox_coefficients_match_lifelines(cohort: pd.DataFrame, ties: str) -> None:
    from lifelines import CoxPHFitter

    ours = cox_ph(cohort[["x1", "x2"]], cohort["time"], cohort["event"], tie_method=ties)

    cph = CoxPHFitter()
    cph.fit(
        cohort[["x1", "x2", "time", "event"]],
        duration_col="time",
        event_col="event",
        fit_options={"step_size": 0.5},
    )
    # lifelines implements Efron; compare that fit only to our Efron.
    #
    # Tolerance note: two independent Newton implementations converge to the same
    # optimum only to within their respective stopping rules, not to machine
    # precision. Observed agreement is ~1e-5 absolute. Asserting tighter would be
    # testing lifelines' stopping tolerance, not our correctness; the real
    # correctness criterion is tested in test_cox_gradient_vanishes_at_optimum.
    if ties == "efron":
        np.testing.assert_allclose(ours.coef, cph.params_.to_numpy(), rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(ours.se, cph.standard_errors_.to_numpy(), rtol=1e-3, atol=1e-4)
    else:
        # Breslow must be close but not identical where ties are present.
        assert np.all(np.abs(ours.coef - cph.params_.to_numpy()) < 0.1)


def test_cox_gradient_vanishes_at_optimum(cohort: pd.DataFrame) -> None:
    """The library-independent correctness criterion.

    A maximum-partial-likelihood estimate is defined by a zero score function.
    Checking that directly is stronger than agreeing with another package, and it
    holds whatever that package's stopping rule happens to be.
    """
    from dormite.survival import _partial_likelihood

    X = cohort[["x1", "x2"]].to_numpy(dtype=float)
    t = cohort["time"].to_numpy(dtype=float)
    e = cohort["event"].to_numpy(dtype=int)

    res = cox_ph(X, t, e)
    _, grad, _ = _partial_likelihood(res.coef, X, t, e, "efron")
    assert np.max(np.abs(grad)) < 1e-6


@needs_lifelines
def test_cox_is_at_least_as_converged_as_lifelines(cohort: pd.DataFrame) -> None:
    """Our optimum must not be worse than the reference implementation's."""
    from lifelines import CoxPHFitter

    from dormite.survival import _partial_likelihood

    X = cohort[["x1", "x2"]].to_numpy(dtype=float)
    t = cohort["time"].to_numpy(dtype=float)
    e = cohort["event"].to_numpy(dtype=int)

    ours = cox_ph(X, t, e)
    cph = CoxPHFitter().fit(
        cohort[["x1", "x2", "time", "event"]], duration_col="time", event_col="event"
    )
    ll_ours, _, _ = _partial_likelihood(ours.coef, X, t, e, "efron")
    ll_theirs, _, _ = _partial_likelihood(cph.params_.to_numpy(), X, t, e, "efron")
    assert ll_ours >= ll_theirs - 1e-9


@needs_lifelines
def test_cox_loglik_matches_lifelines(cohort: pd.DataFrame) -> None:
    from lifelines import CoxPHFitter

    ours = cox_ph(cohort[["x1", "x2"]], cohort["time"], cohort["event"])
    cph = CoxPHFitter().fit(
        cohort[["x1", "x2", "time", "event"]], duration_col="time", event_col="event"
    )
    assert ours.loglik == pytest.approx(cph.log_likelihood_, rel=1e-6)


def test_cox_recovers_the_simulated_effect(cohort: pd.DataFrame) -> None:
    """Sanity check on the generative truth, not just on agreement."""
    res = cox_ph(cohort[["x1", "x2"]], cohort["time"], cohort["event"])
    s = res.summary()
    assert s.loc["x1", "coef"] == pytest.approx(0.8, abs=0.25)
    assert s.loc["x2", "coef"] == pytest.approx(-0.5, abs=0.35)
    assert s.loc["x1", "p"] < 1e-4


def test_cox_converges_and_reports_it(cohort: pd.DataFrame) -> None:
    res = cox_ph(cohort[["x1", "x2"]], cohort["time"], cohort["event"])
    assert res.converged
    assert res.iterations < 20
    assert res.n == len(cohort)
    assert res.n_events == int(cohort["event"].sum())


def test_tie_method_is_recorded(cohort: pd.DataFrame) -> None:
    """A Breslow fit must never be mistaken for an Efron fit after the event."""
    assert cox_ph(cohort[["x1"]], cohort["time"], cohort["event"]).tie_method == "efron"
    assert (
        cox_ph(cohort[["x1"]], cohort["time"], cohort["event"], tie_method="breslow").tie_method
        == "breslow"
    )


def test_efron_and_breslow_differ_when_ties_are_heavy() -> None:
    """With many ties Breslow shrinks the coefficient; that is the known bias."""
    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(size=n)
    time = rng.integers(1, 4, size=n).astype(float)  # only three distinct times
    event = (x + rng.normal(scale=0.5, size=n) > 0).astype(int)
    ef = cox_ph(x.reshape(-1, 1), time, event, tie_method="efron")
    br = cox_ph(x.reshape(-1, 1), time, event, tie_method="breslow")
    assert abs(float(ef.coef[0])) > abs(float(br.coef[0]))


def test_hazard_ratio_and_interval_are_consistent(cohort: pd.DataFrame) -> None:
    res = cox_ph(cohort[["x1", "x2"]], cohort["time"], cohort["event"])
    ci = res.confidence_interval()
    np.testing.assert_allclose(res.hazard_ratio, np.exp(res.coef))
    assert np.all(ci[:, 0] < res.hazard_ratio)
    assert np.all(res.hazard_ratio < ci[:, 1])


def test_likelihood_ratio_detects_signal(cohort: pd.DataFrame) -> None:
    res = cox_ph(cohort[["x1", "x2"]], cohort["time"], cohort["event"])
    assert res.likelihood_ratio_p < 1e-6
    assert res.loglik > res.loglik_null


def test_null_covariate_is_not_significant() -> None:
    rng = np.random.default_rng(11)
    n = 300
    x = rng.normal(size=n)
    time = rng.exponential(10, size=n)
    event = rng.binomial(1, 0.6, size=n)
    res = cox_ph(x.reshape(-1, 1), time, event)
    assert res.p[0] > 0.05


# ------------------------------------------------------------ input checks


def test_no_events_raises() -> None:
    with pytest.raises(ValueError, match="no events observed"):
        cox_ph(np.ones((5, 1)), np.arange(1.0, 6.0), np.zeros(5))


def test_bad_event_coding_raises() -> None:
    with pytest.raises(ValueError, match="only 0 and 1"):
        cox_ph(np.ones((3, 1)), np.array([1.0, 2, 3]), np.array([0, 1, 2]))


def test_negative_time_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        cox_ph(np.ones((3, 1)), np.array([-1.0, 2, 3]), np.array([1, 1, 0]))


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        cox_ph(np.ones((4, 1)), np.array([1.0, 2, 3]), np.array([1, 1, 0]))


def test_non_finite_covariate_raises() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        cox_ph(np.array([[1.0], [np.nan], [3.0]]), np.array([1.0, 2, 3]), np.array([1, 1, 0]))


def test_ridge_stabilises_separated_data() -> None:
    """A perfectly separating covariate diverges unpenalised."""
    x = np.array([[0.0]] * 10 + [[1.0]] * 10)
    time = np.concatenate([np.arange(1.0, 11.0), np.arange(11.0, 21.0)])
    event = np.ones(20, dtype=int)
    res = cox_ph(x, time, event, ridge=1.0)
    assert np.isfinite(res.coef).all()


# ---------------------------------------------------------- Kaplan-Meier


def test_kaplan_meier_matches_hand_calculation() -> None:
    """Four subjects, one censored: S falls to 0.75 then 0.375."""
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1, 0, 1, 1])
    km = kaplan_meier(time, event)["all"]
    # t=1: 1 - 1/4 = 0.75; t=3: 0.75 * (1 - 1/2) = 0.375; t=4: 0.375 * 0 = 0
    np.testing.assert_allclose(km.survival, [0.75, 0.375, 0.0])
    np.testing.assert_allclose(km.time, [1.0, 3.0, 4.0])
    np.testing.assert_array_equal(km.n_risk, [4, 2, 1])


@needs_lifelines
def test_kaplan_meier_matches_lifelines(cohort: pd.DataFrame) -> None:
    from lifelines import KaplanMeierFitter

    km = kaplan_meier(cohort["time"], cohort["event"])["all"]
    kmf = KaplanMeierFitter().fit(cohort["time"], cohort["event"])
    for t in [1.0, 3.0, 5.0, 10.0]:
        assert km.at(t) == pytest.approx(float(kmf.predict(t)), abs=1e-9)


def test_kaplan_meier_groups_are_separate(cohort: pd.DataFrame) -> None:
    grp = np.where(cohort["x1"] > 0, "high", "low")
    km = kaplan_meier(cohort["time"], cohort["event"], grp)
    assert set(km) == {"high", "low"}
    # x1 raises the hazard, so the high group must do worse at 5 units.
    assert km["high"].at(5.0) < km["low"].at(5.0)


def test_km_confidence_interval_stays_in_unit_interval(cohort: pd.DataFrame) -> None:
    km = kaplan_meier(cohort["time"], cohort["event"])["all"]
    ci = km.confidence_interval()
    finite = np.isfinite(ci)
    assert finite.any()
    assert np.all(ci[finite] >= 0.0) and np.all(ci[finite] <= 1.0)
    # Bounds must bracket the estimate wherever they are estimable.
    rows = np.isfinite(ci).all(axis=1)
    assert np.all(ci[rows, 0] <= km.survival[rows] + 1e-12)
    assert np.all(km.survival[rows] <= ci[rows, 1] + 1e-12)


def test_km_interval_is_nan_where_not_estimable() -> None:
    """Once survival reaches zero the interval is undefined, not (0, 1)."""
    km = kaplan_meier(np.array([1.0, 2.0]), np.array([1, 1]))["all"]
    ci = km.confidence_interval()
    assert km.survival[-1] == 0.0
    assert np.all(np.isnan(ci[-1]))


def test_km_before_first_event_is_one() -> None:
    km = kaplan_meier(np.array([5.0, 6.0]), np.array([1, 1]))["all"]
    assert km.at(0.0) == 1.0
    assert km.at(4.9) == 1.0


def test_km_is_monotone_non_increasing(cohort: pd.DataFrame) -> None:
    km = kaplan_meier(cohort["time"], cohort["event"])["all"]
    assert np.all(np.diff(km.survival) <= 1e-12)


# -------------------------------------------------------------- log-rank


@needs_lifelines
def test_logrank_matches_lifelines(cohort: pd.DataFrame) -> None:
    from lifelines.statistics import logrank_test as ll_logrank

    grp = np.where(cohort["x1"] > 0, "high", "low")
    ours = logrank_test(cohort["time"], cohort["event"], grp)

    a = cohort[grp == "high"]
    b = cohort[grp == "low"]
    ref = ll_logrank(a["time"], b["time"], a["event"], b["event"])
    assert ours["chi2"] == pytest.approx(float(ref.test_statistic), rel=1e-6)
    assert ours["p"] == pytest.approx(float(ref.p_value), rel=1e-6)


def test_logrank_detects_no_difference() -> None:
    rng = np.random.default_rng(3)
    n = 400
    time = rng.exponential(10, size=n)
    event = rng.binomial(1, 0.7, size=n)
    grp = rng.binomial(1, 0.5, size=n).astype(str)
    assert logrank_test(time, event, grp)["p"] > 0.05


def test_logrank_handles_three_groups(cohort: pd.DataFrame) -> None:
    grp = pd.qcut(cohort["x1"], 3, labels=["lo", "mid", "hi"]).astype(str)
    res = logrank_test(cohort["time"], cohort["event"], grp)
    assert res["df"] == 2.0
    assert res["p"] < 0.01


def test_logrank_single_group_raises(cohort: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="at least two groups"):
        logrank_test(cohort["time"], cohort["event"], np.full(len(cohort), "one"))


# ----------------------------------------------- proportional hazards check


def test_schoenfeld_accepts_proportional_data(cohort: pd.DataFrame) -> None:
    """Data simulated under proportional hazards must not be flagged."""
    res = cox_ph(cohort[["x1", "x2"]], cohort["time"], cohort["event"])
    ph = schoenfeld_test(res, cohort[["x1", "x2"]], cohort["time"], cohort["event"])
    assert set(ph.index) == {"x1", "x2"}
    assert ph.loc["x1", "p"] > 0.01


def test_schoenfeld_flags_a_time_varying_effect() -> None:
    """A covariate that only acts late must be caught.

    This is the clinically relevant failure mode for a dormancy biomarker: an
    effect that appears only after several years of follow-up.
    """
    rng = np.random.default_rng(42)
    n = 600
    x = rng.binomial(1, 0.5, size=n).astype(float)

    # Piecewise-exponential with crossing hazards, which is an unambiguous
    # violation: group 1 has hazard 0.40 before t=3 and 0.01 after, group 0 has
    # a constant 0.06. Early on group 1 is far worse, later far better, so no
    # single hazard ratio can describe the data.
    cut, h1_early, h1_late, h0 = 3.0, 0.40, 0.01, 0.06
    u = rng.uniform(size=n)
    time = np.empty(n)

    g1 = x == 1
    p_early = 1.0 - np.exp(-h1_early * cut)
    u1 = u[g1]
    early = u1 < p_early
    t1 = np.empty(u1.size)
    t1[early] = -np.log(1.0 - u1[early]) / h1_early
    t1[~early] = cut - np.log((1.0 - u1[~early]) / (1.0 - p_early)) / h1_late
    time[g1] = t1
    time[~g1] = -np.log(1.0 - u[~g1]) / h0

    cens = rng.uniform(5.0, 60.0, size=n)
    event = (time <= cens).astype(int)
    time = np.minimum(time, cens)

    res = cox_ph(x.reshape(-1, 1), time, event)
    ph = schoenfeld_test(res, x.reshape(-1, 1), time, event)
    assert ph.iloc[0]["p"] < 0.05, f"PH violation not detected: {ph.to_dict()}"


def test_schoenfeld_requires_enough_events() -> None:
    x = np.array([[0.0], [1.0], [0.0]])
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([1, 0, 0])
    res = cox_ph(x, time, event)
    with pytest.raises(ValueError, match="too few events"):
        schoenfeld_test(res, x, time, event)
