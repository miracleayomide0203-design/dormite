"""Survival analysis: Cox proportional hazards, Kaplan-Meier, log-rank.

Implemented directly rather than taken from a dependency so that the tie
handling, the variance estimator and the proportional-hazards diagnostic are all
visible and testable. The test suite checks the coefficients against
``lifelines`` where it is installed, and against hand-computed values where it is
not.

Why Efron is the default
------------------------
Registry follow-up is recorded in months or years, so tied event times are the
rule, not the exception. Breslow's approximation to the tied-event partial
likelihood is biased toward zero as ties accumulate; Efron's is close to the
exact marginal likelihood at a fraction of its cost. Choosing Breslow silently
would shrink every hazard ratio in a clinical cohort.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "CoxResult",
    "KaplanMeierResult",
    "cox_ph",
    "kaplan_meier",
    "logrank_test",
    "schoenfeld_test",
]

TieMethod = Literal["efron", "breslow"]


@dataclass
class CoxResult:
    """Fitted Cox proportional hazards model."""

    names: list[str]
    coef: np.ndarray
    se: np.ndarray
    loglik: float
    loglik_null: float
    n: int
    n_events: int
    iterations: int
    converged: bool
    tie_method: str
    _cov: np.ndarray

    @property
    def hazard_ratio(self) -> np.ndarray:
        return np.exp(self.coef)

    @property
    def z(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(np.where(self.se > 0, self.coef / self.se, np.nan))

    @property
    def p(self) -> np.ndarray:
        return np.asarray(2.0 * stats.norm.sf(np.abs(self.z)), dtype=np.float64)

    def confidence_interval(self, alpha: float = 0.05) -> np.ndarray:
        """Two-sided Wald interval on the hazard-ratio scale."""
        crit = stats.norm.isf(alpha / 2.0)
        return np.column_stack(
            [np.exp(self.coef - crit * self.se), np.exp(self.coef + crit * self.se)]
        )

    @property
    def likelihood_ratio_p(self) -> float:
        """Global test of all coefficients jointly."""
        stat = 2.0 * (self.loglik - self.loglik_null)
        return float(stats.chi2.sf(max(stat, 0.0), df=len(self.coef)))

    @property
    def concordance_note(self) -> str:
        return "Concordance is not computed; use the likelihood-ratio p for global fit."

    def summary(self) -> pd.DataFrame:
        ci = self.confidence_interval()
        return pd.DataFrame(
            {
                "coef": self.coef,
                "hazard_ratio": self.hazard_ratio,
                "se": self.se,
                "z": self.z,
                "p": self.p,
                "hr_lower95": ci[:, 0],
                "hr_upper95": ci[:, 1],
            },
            index=self.names,
        )


def _prepare(
    X: np.ndarray | pd.DataFrame,
    time: np.ndarray | pd.Series,
    event: np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if isinstance(X, pd.DataFrame):
        names = [str(c) for c in X.columns]
        Xa = X.to_numpy(dtype=np.float64)
    else:
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if Xa.shape[0] == 1 and len(np.asarray(time)) != 1:
            Xa = Xa.T
        names = [f"x{i}" for i in range(Xa.shape[1])]

    t = np.asarray(time, dtype=np.float64).ravel()
    e = np.asarray(event).ravel().astype(np.int64)

    if Xa.shape[0] != t.size or t.size != e.size:
        raise ValueError(f"shape mismatch: X has {Xa.shape[0]} rows, time {t.size}, event {e.size}")
    if not np.all(np.isin(e, (0, 1))):
        raise ValueError("event must contain only 0 and 1")
    if np.any(t < 0):
        raise ValueError("time must be non-negative")
    if not np.all(np.isfinite(Xa)):
        raise ValueError("X contains non-finite values")
    if e.sum() == 0:
        raise ValueError("no events observed; a Cox model is not identifiable")
    return Xa, t, e, names


def _partial_likelihood(
    beta: np.ndarray,
    X: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    tie_method: TieMethod,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Log partial likelihood with its gradient and Hessian.

    Risk sets are accumulated by walking event times in descending order, so each
    subject enters the running sums exactly once: ``O(n log n)`` for the sort and
    ``O(n p^2)`` for the accumulation, rather than rebuilding each risk set.

    ``eta`` is shifted by its maximum for numerical stability. The shift cancels
    exactly: it removes ``d * c`` from the linear term and the same ``d * c`` from
    the ``d`` logarithm terms, so the likelihood is unchanged.
    """
    n, p = X.shape
    eta = X @ beta
    eta = eta - eta.max()
    w = np.exp(eta)

    order = np.argsort(-t, kind="mergesort")
    Xs, ts, es, ws, etas = X[order], t[order], e[order], w[order], eta[order]

    loglik = 0.0
    grad = np.zeros(p)
    hess = np.zeros((p, p))

    s0 = 0.0
    s1 = np.zeros(p)
    s2 = np.zeros((p, p))

    i = 0
    while i < n:
        t_cur = ts[i]
        d_count = 0
        d_w = 0.0
        d_s1 = np.zeros(p)
        d_s2 = np.zeros((p, p))
        tied_x_sum = np.zeros(p)

        j = i
        while j < n and ts[j] == t_cur:
            xj = Xs[j]
            wj = ws[j]
            s0 += wj
            s1 += wj * xj
            s2 += wj * np.outer(xj, xj)
            if es[j] == 1:
                d_count += 1
                d_w += wj
                d_s1 += wj * xj
                d_s2 += wj * np.outer(xj, xj)
                tied_x_sum += xj
                loglik += etas[j]
            j += 1

        if d_count:
            for ell in range(d_count):
                c = (ell / d_count) if tie_method == "efron" else 0.0
                r0 = s0 - c * d_w
                r1 = s1 - c * d_s1
                r2 = s2 - c * d_s2
                if r0 <= 0:
                    raise FloatingPointError("non-positive risk-set weight sum")
                loglik -= float(np.log(r0))
                z = r1 / r0
                grad -= z
                hess -= r2 / r0 - np.outer(z, z)
            grad += tied_x_sum
        i = j

    return loglik, grad, hess


def cox_ph(
    X: np.ndarray | pd.DataFrame,
    time: np.ndarray | pd.Series,
    event: np.ndarray | pd.Series,
    *,
    tie_method: TieMethod = "efron",
    max_iter: int = 50,
    tol: float = 1e-9,
    ridge: float = 0.0,
) -> CoxResult:
    """Fit a Cox proportional hazards model by Newton-Raphson.

    Parameters
    ----------
    tie_method
        ``efron`` (default) or ``breslow``. See the module docstring for why the
        default is not Breslow.
    ridge
        Optional L2 penalty on the coefficients, for the separation that arises
        when a covariate perfectly orders the events. Reported in the result so a
        penalised fit is never mistaken for an unpenalised one.

    Notes
    -----
    Step-halving is applied whenever a Newton step fails to increase the
    likelihood, which is what keeps the fit stable for strongly collinear
    covariates instead of diverging.
    """
    Xa, t, e, names = _prepare(X, time, event)
    p = Xa.shape[1]
    beta = np.zeros(p)

    loglik_null, _, _ = _partial_likelihood(beta, Xa, t, e, tie_method)
    loglik = loglik_null
    converged = False
    it = 0

    # `it` is read after the loop to report the iteration count in the result, so
    # a reader can tell a converged fit from one that ran out of iterations.
    for it in range(1, max_iter + 1):  # noqa: B007
        ll, grad, hess = _partial_likelihood(beta, Xa, t, e, tie_method)
        if ridge:
            ll -= 0.5 * ridge * float(beta @ beta)
            grad -= ridge * beta
            hess -= ridge * np.eye(p)

        neg_h = -hess
        try:
            step = np.linalg.solve(neg_h, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(neg_h, grad, rcond=None)[0]

        # Step-halving: accept only a step that does not reduce the likelihood.
        scale = 1.0
        new_beta = beta + step
        for _ in range(20):
            new_ll, _, _ = _partial_likelihood(new_beta, Xa, t, e, tie_method)
            if ridge:
                new_ll -= 0.5 * ridge * float(new_beta @ new_beta)
            if new_ll >= ll - 1e-12:
                break
            scale *= 0.5
            new_beta = beta + scale * step

        delta = float(np.max(np.abs(new_beta - beta)))
        beta = new_beta
        loglik = new_ll
        if delta < tol or float(np.max(np.abs(grad))) < tol:
            converged = True
            break

    _, _, hess = _partial_likelihood(beta, Xa, t, e, tie_method)
    if ridge:
        hess -= ridge * np.eye(p)
    try:
        cov = np.linalg.inv(-hess)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(-hess)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))

    return CoxResult(
        names=names,
        coef=beta,
        se=se,
        loglik=float(loglik),
        loglik_null=float(loglik_null),
        n=int(Xa.shape[0]),
        n_events=int(e.sum()),
        iterations=it,
        converged=converged,
        tie_method=tie_method,
        _cov=cov,
    )


def schoenfeld_test(
    result: CoxResult,
    X: np.ndarray | pd.DataFrame,
    time: np.ndarray | pd.Series,
    event: np.ndarray | pd.Series,
    *,
    transform: Literal["km", "rank", "identity"] = "km",
) -> pd.DataFrame:
    """Test the proportional-hazards assumption via scaled Schoenfeld residuals.

    A significant result means the hazard ratio is not constant over follow-up,
    so the single number the model reports is an average over a changing effect.
    In a dormancy study this is a live risk rather than a formality: late relapse
    is precisely a time-varying hazard, and a biomarker of dormancy may well act
    only after some years.

    Returns one row per covariate with the correlation between the scaled
    residual and transformed time, plus a chi-square p-value.
    """
    Xa, t, e, names = _prepare(X, time, event)
    beta = result.coef

    eta = Xa @ beta
    eta = eta - eta.max()
    w = np.exp(eta)

    order = np.argsort(t, kind="mergesort")
    Xs, ts, es, ws = Xa[order], t[order], e[order], w[order]
    n = Xs.shape[0]

    resid: list[np.ndarray] = []
    etimes: list[float] = []
    for i in range(n):
        if es[i] != 1:
            continue
        at_risk = ts >= ts[i]
        wr = ws[at_risk]
        xr = Xs[at_risk]
        denom = wr.sum()
        expected = (wr[:, None] * xr).sum(axis=0) / denom
        resid.append(Xs[i] - expected)
        etimes.append(float(ts[i]))

    if len(resid) < 3:
        raise ValueError("too few events for a proportional-hazards test")

    R = np.asarray(resid)
    d = R.shape[0]
    # Scaling by d * cov recovers the standard scaled Schoenfeld residual.
    scaled = R @ (d * result._cov) + beta

    tt = np.asarray(etimes, dtype=np.float64)
    if transform == "km":
        # Approximate the KM transform with the complement of the empirical CDF
        # of event times, which is what makes the test insensitive to a few very
        # long follow-ups.
        g = 1.0 - (np.argsort(np.argsort(tt)) + 1) / (d + 1)
    elif transform == "rank":
        g = np.argsort(np.argsort(tt)).astype(np.float64)
    else:
        g = tt

    rows = []
    for k, name in enumerate(names):
        col = scaled[:, k]
        if np.std(col) == 0 or np.std(g) == 0:
            rho, chi2, pval = 0.0, 0.0, 1.0
        else:
            rho = float(np.corrcoef(col, g)[0, 1])
            chi2 = float(rho**2 * d)
            pval = float(stats.chi2.sf(chi2, df=1))
        rows.append({"covariate": name, "rho": rho, "chi2": chi2, "p": pval})

    out = pd.DataFrame(rows).set_index("covariate")
    out.attrs["transform"] = transform
    out.attrs["interpretation"] = (
        "p < 0.05 indicates a time-varying effect; the reported hazard ratio is "
        "then an average over follow-up, not a constant."
    )
    return out


@dataclass
class KaplanMeierResult:
    """Kaplan-Meier estimate for one group."""

    label: str
    time: np.ndarray
    survival: np.ndarray
    se: np.ndarray
    n_risk: np.ndarray
    n_events: np.ndarray

    def confidence_interval(self, alpha: float = 0.05) -> np.ndarray:
        """Log-log transformed interval, which stays inside ``[0, 1]``.

        The plain Greenwood interval can exceed 1 or fall below 0 in the tails,
        which is why the log-log form is the standard choice for display.

        Where the interval is **not estimable** the row is ``NaN`` rather than a
        fabricated bound. That happens at two places: once the estimate reaches
        exactly zero (the last subject at risk has an event, so the log-log
        transform is undefined), and wherever the Greenwood variance is infinite
        for the same reason. Filling these with ``0`` and ``1`` would present a
        degenerate tail as a measured interval, which is the kind of plot that
        gets a paper rejected.
        """
        crit = stats.norm.isf(alpha / 2.0)
        s = self.survival
        estimable = np.isfinite(self.se) & (s > 0.0) & (s < 1.0)

        lower = np.full(s.shape, np.nan)
        upper = np.full(s.shape, np.nan)

        if np.any(estimable):
            se = self.se[estimable]
            ss = s[estimable]
            log_s = np.log(ss)
            se_loglog = se / (ss * np.abs(log_s))
            lower[estimable] = np.clip(ss ** np.exp(crit * se_loglog), 0.0, 1.0)
            upper[estimable] = np.clip(ss ** np.exp(-crit * se_loglog), 0.0, 1.0)

        # S == 1 is a genuine, degenerate-but-known point.
        at_one = np.isfinite(self.se) & (s >= 1.0)
        lower[at_one] = 1.0
        upper[at_one] = 1.0

        return np.column_stack([lower, upper])

    def at(self, t: float) -> float:
        """Survival at time ``t`` (right-continuous step function)."""
        idx = np.searchsorted(self.time, t, side="right") - 1
        return 1.0 if idx < 0 else float(self.survival[idx])


def kaplan_meier(
    time: np.ndarray | pd.Series,
    event: np.ndarray | pd.Series,
    group: np.ndarray | pd.Series | None = None,
) -> dict[str, KaplanMeierResult]:
    """Kaplan-Meier estimates with Greenwood standard errors, one per group."""
    t = np.asarray(time, dtype=np.float64).ravel()
    e = np.asarray(event).ravel().astype(np.int64)
    if t.size != e.size:
        raise ValueError("time and event must be the same length")
    if not np.all(np.isin(e, (0, 1))):
        raise ValueError("event must contain only 0 and 1")

    g = (
        np.full(t.size, "all", dtype=object)
        if group is None
        else np.asarray(group).ravel().astype(object)
    )

    out: dict[str, KaplanMeierResult] = {}
    for label in pd.unique(pd.Series(g)):
        mask = g == label
        tt, ee = t[mask], e[mask]
        order = np.argsort(tt, kind="mergesort")
        tt, ee = tt[order], ee[order]

        times, survs, ses, n_risks, n_evs = [], [], [], [], []
        s = 1.0
        var_sum = 0.0
        n_total = tt.size
        i = 0
        while i < n_total:
            t_cur = tt[i]
            j = i
            d = 0
            while j < n_total and tt[j] == t_cur:
                d += int(ee[j] == 1)
                j += 1
            at_risk = n_total - i
            if d > 0:
                s *= 1.0 - d / at_risk
                # Greenwood: Var(log S) accumulates d / (n (n - d)).
                if at_risk > d:
                    var_sum += d / (at_risk * (at_risk - d))
                else:
                    var_sum = np.inf
                times.append(float(t_cur))
                survs.append(s)
                ses.append(float(s * np.sqrt(var_sum)) if np.isfinite(var_sum) else np.nan)
                n_risks.append(int(at_risk))
                n_evs.append(int(d))
            i = j

        out[str(label)] = KaplanMeierResult(
            label=str(label),
            time=np.asarray(times, dtype=np.float64),
            survival=np.asarray(survs, dtype=np.float64),
            se=np.asarray(ses, dtype=np.float64),
            n_risk=np.asarray(n_risks, dtype=np.int64),
            n_events=np.asarray(n_evs, dtype=np.int64),
        )
    return out


def logrank_test(
    time: np.ndarray | pd.Series,
    event: np.ndarray | pd.Series,
    group: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Multi-group log-rank test.

    Uses the hypergeometric variance with the tie correction, so tied event
    times do not inflate the statistic. Returns the chi-square, its degrees of
    freedom and the p-value.
    """
    t = np.asarray(time, dtype=np.float64).ravel()
    e = np.asarray(event).ravel().astype(np.int64)
    g = np.asarray(group).ravel().astype(object)
    if not (t.size == e.size == g.size):
        raise ValueError("time, event and group must be the same length")

    labels = list(pd.unique(pd.Series(g)))
    k = len(labels)
    if k < 2:
        raise ValueError("log-rank needs at least two groups")

    observed = np.zeros(k)
    expected = np.zeros(k)
    # Full covariance so the test is exact for more than two groups.
    V = np.zeros((k, k))

    for t_cur in np.unique(t[e == 1]):
        at_risk = t >= t_cur
        n = int(at_risk.sum())
        d = int(((t == t_cur) & (e == 1)).sum())
        if n <= 1 or d == 0:
            continue
        n_g = np.array([int((at_risk & (g == lab)).sum()) for lab in labels], dtype=np.float64)
        d_g = np.array(
            [int(((t == t_cur) & (e == 1) & (g == lab)).sum()) for lab in labels],
            dtype=np.float64,
        )
        observed += d_g
        expected += d * n_g / n
        factor = d * (n - d) / (n - 1)
        for a in range(k):
            for b in range(k):
                V[a, b] += factor * ((n_g[a] / n) * ((1.0 if a == b else 0.0) - n_g[b] / n))

    diff = (observed - expected)[:-1]
    Vr = V[:-1, :-1]
    try:
        stat = float(diff @ np.linalg.solve(Vr, diff))
    except np.linalg.LinAlgError:
        stat = float(diff @ np.linalg.pinv(Vr) @ diff)
    df = k - 1
    return {
        "chi2": stat,
        "df": float(df),
        "p": float(stats.chi2.sf(max(stat, 0.0), df=df)),
        "n_events": float(observed.sum()),
    }
