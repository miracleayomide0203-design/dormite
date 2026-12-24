#!/usr/bin/env python3
"""Dormancy and dsRNA-axis scores against overall survival in SCAN-B (GSE96058).

This is the survival stage of dormiTE run on a real patient cohort. It exists
because machinery that has never been run on patient data is an untested claim.

Design (pre-specified before the models were fitted)
----------------------------------------------------
Three scores are tested, each in two models:

  1. unadjusted: score alone;
  2. adjusted:   score + age, tumour size, nodal status, histological grade,
                 ER status, HER2 status and PAM50 subtype.

The adjusted model is the one that matters. A dormancy score built from arrest
and proliferation markers is, by construction, close to the inverse of
proliferation, and proliferation is already the dominant prognostic axis in
breast cancer through grade and PAM50 subtype. An unadjusted association would
therefore be uninformative: the question is whether the score carries anything
these factors do not. The three primary tests are the adjusted ones, and their
p-values are Benjamini-Hochberg corrected across the three.

Proportional hazards is checked for every model with scaled Schoenfeld
residuals. A null result is reported as a null result.

Known limitations
-----------------
* **Overall survival, not relapse-free survival.** The GEO deposit carries
  overall survival only. Dormancy is a hypothesis about *late relapse*, so the
  endpoint is not the one the hypothesis is really about. Follow-up is also
  short (median 4.4 years) for a question about late events.
* **No locus-level TE expression.** SCAN-B provides gene-level values, so
  ``ir_dsrna_load`` cannot be computed here and no TE result is claimed.
* **Primary tumours, not disseminated tumour cells.** The dormant cells of the
  advert's hypothesis are in bone marrow; these are bulk primary tumours.

So this tests the *scoring and survival machinery* on real outcome data, and
asks a real question of it. It is not a test of the TE hypothesis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dormite.de import benjamini_hochberg
from dormite.scoring import (
    INTERFERON_STIMULATED,
    adar_buffer_score,
    dormancy_score,
    signature_score,
)
from dormite.survival import cox_ph, kaplan_meier, logrank_test, schoenfeld_test

PRIMARY_SCORES = ("dormancy", "adar_buffer", "isg")


def load(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    clin = pd.read_csv(data_dir / "scanb_clinical.tsv", sep="\t")
    expr = pd.read_csv(data_dir / "scanb_marker_expression.tsv.gz", sep="\t", index_col=0)

    # Drop the 136 technical replicates: they are repeat libraries of patients
    # already in the cohort, so keeping both would duplicate those patients and
    # understate the standard errors.
    is_replicate = clin["sample_id"].astype(str).str.endswith("repl")
    clin = clin.loc[~is_replicate].copy()
    expr = expr.loc[:, [c for c in expr.columns if not str(c).endswith("repl")]]
    expr = expr.loc[:, [c for c in expr.columns if c in set(clin["sample_id"])]]
    clin = clin.set_index("sample_id").loc[expr.columns].reset_index()
    return clin, expr


def build_covariates(clin: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Established prognostic factors, as a design matrix."""
    cov = pd.DataFrame(index=clin.index)
    cov["age_per_10y"] = pd.to_numeric(clin["age"], errors="coerce") / 10.0
    size = pd.to_numeric(clin["tumor_size"], errors="coerce")
    cov["log2_size_mm"] = np.log2(size.where(size > 0))
    cov["node_positive"] = (clin["node_status"] == "NodePositive").astype(float)
    cov["node_positive"] = cov["node_positive"].where(
        clin["node_status"].isin(["NodePositive", "NodeNegative"])
    )
    grade = clin["grade"].where(clin["grade"].isin(["G1", "G2", "G3"]))
    cov["grade_G2"] = (grade == "G2").astype(float).where(grade.notna())
    cov["grade_G3"] = (grade == "G3").astype(float).where(grade.notna())
    cov["er_positive"] = pd.to_numeric(clin["er"], errors="coerce")
    cov["her2_positive"] = pd.to_numeric(clin["her2"], errors="coerce")
    pam = clin["pam50"].where(clin["pam50"].isin(["LumA", "LumB", "Her2", "Basal", "Normal"]))
    for level in ("LumB", "Her2", "Basal", "Normal"):  # LumA is the reference
        cov[f"pam50_{level}"] = (pam == level).astype(float).where(pam.notna())
    return cov, cov.notna().all(axis=1)


def zscore(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / x.std(ddof=1)


def fit(
    label: str,
    design: pd.DataFrame,
    time: pd.Series,
    event: pd.Series,
    *,
    adjusted: bool,
) -> dict:
    res = cox_ph(design, time, event)
    ph = schoenfeld_test(res, design, time, event)
    term = design.columns[0]
    i = 0
    ci = res.confidence_interval()
    # schoenfeld_test indexes rows by covariate name and reports no global row,
    # so the strictest available summary is the smallest per-covariate p-value.
    min_ph = float(ph["p"].min())
    # confidence_interval() is already on the hazard-ratio scale: do not exponentiate
    # it again. The assertion below is what caught that mistake the first time.
    hr, lo, hi = float(res.hazard_ratio[i]), float(ci[i, 0]), float(ci[i, 1])
    if not lo <= hr <= hi:
        raise AssertionError(
            f"{label}: hazard ratio {hr:.4g} is outside its own interval "
            f"({lo:.4g}, {hi:.4g}) - the interval is on the wrong scale"
        )
    return {
        "model": label,
        "adjusted": adjusted,
        "term": term,
        "n": int(res.n),
        "n_events": int(res.n_events),
        "converged": bool(res.converged),
        "coef": float(res.coef[i]),
        "hazard_ratio": hr,
        "ci_low": lo,
        "ci_high": hi,
        "p": float(res.p[i]),
        "ph_p_term": float(ph.loc[term, "p"]),
        "ph_p_min_any_covariate": min_ph,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/scanb_survival.json")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    clin, expr = load(data_dir)
    print(f"cohort: {len(clin)} patients, {expr.shape[0]} marker genes")

    time = pd.to_numeric(clin["time"], errors="coerce") / 365.25
    event = pd.to_numeric(clin["event"], errors="coerce")
    print(f"        {int(event.sum())} deaths, median follow-up {time.median():.2f} years")

    # --- scores -----------------------------------------------------------
    scores = pd.DataFrame(index=clin.index)
    dorm = dormancy_score(expr)
    adar = adar_buffer_score(expr)
    isg = signature_score(expr, up=INTERFERON_STIMULATED, name="isg")
    for name, result in (("dormancy", dorm), ("adar_buffer", adar), ("isg", isg)):
        scores[name] = zscore(pd.Series(np.asarray(result.values, dtype=float), index=clin.index))
        print(f"  {name:12s} {result.n_features_used}/{result.n_features_requested} markers used")
    print("\nscore correlations (Spearman):")
    print(scores.corr(method="spearman").round(3).to_string())

    cov, complete = build_covariates(clin)
    print(f"\ncomplete covariates: {int(complete.sum())} of {len(clin)} patients")

    # --- models -----------------------------------------------------------
    rows: list[dict] = []
    for name in PRIMARY_SCORES:
        rows.append(fit(f"{name} unadjusted", scores[[name]], time, event, adjusted=False))
        design = pd.concat([scores[[name]], cov], axis=1).loc[complete]
        rows.append(
            fit(f"{name} adjusted", design, time.loc[complete], event.loc[complete], adjusted=True)
        )

    table = pd.DataFrame(rows)
    # Correct across the three pre-specified primary tests only, which are the
    # adjusted models. Selecting them by name is a trap: "unadjusted" ends with
    # "adjusted", so a string test silently corrects all six.
    primary = table["adjusted"].to_numpy(dtype=bool)
    assert primary.sum() == len(PRIMARY_SCORES), f"expected 3 primary tests, got {primary.sum()}"
    table["p_bh"] = np.nan
    table.loc[primary, "p_bh"] = benjamini_hochberg(table.loc[primary, "p"].to_numpy())

    print("\n=== Cox proportional hazards, overall survival ===")
    show = table[
        ["model", "n", "n_events", "hazard_ratio", "ci_low", "ci_high", "p", "p_bh", "ph_p_term"]
    ].copy()
    for c in ("hazard_ratio", "ci_low", "ci_high"):
        show[c] = show[c].round(3)
    for c in ("p", "p_bh", "ph_p_term"):
        show[c] = show[c].map(lambda v: "—" if pd.isna(v) else f"{v:.3g}")
    print(show.to_string(index=False))

    # --- interaction: does the dsRNA axis matter more in arrested tumours? --
    inter = pd.DataFrame(
        {
            "dormancy_x_adar": zscore(scores["dormancy"] * scores["adar_buffer"]),
            "dormancy": scores["dormancy"],
            "adar_buffer": scores["adar_buffer"],
        }
    )
    inter_design = pd.concat([inter, cov], axis=1).loc[complete]
    interaction = fit(
        "dormancy x adar_buffer adjusted",
        inter_design,
        time.loc[complete],
        event.loc[complete],
        adjusted=True,
    )
    print(
        f"\ninteraction  HR {interaction['hazard_ratio']:.3f} "
        f"({interaction['ci_low']:.3f}-{interaction['ci_high']:.3f})  p={interaction['p']:.3g}"
    )

    # --- Kaplan-Meier by tertile, for display ------------------------------
    km_out: dict[str, dict] = {}
    for name in PRIMARY_SCORES:
        tertile = pd.qcut(scores[name], 3, labels=["low", "mid", "high"])
        curves = kaplan_meier(time, event, tertile.astype(str))
        lr = logrank_test(time, event, tertile.astype(str))
        km_out[name] = {
            "logrank": {k: float(v) for k, v in lr.items()},
            "curves": {
                label: {
                    "time": [float(t) for t in c.time],
                    "survival": [float(s) for s in c.survival],
                    "n_risk": [int(n) for n in c.n_risk],
                }
                for label, c in curves.items()
            },
            "five_year_survival": {
                label: (float(c.at(5.0)) if len(c.time) else float("nan"))
                for label, c in curves.items()
            },
        }
        print(
            f"\n{name} tertiles: log-rank p={lr['p']:.3g}; "
            + ", ".join(
                f"{k} {100 * v:.1f}%" for k, v in sorted(km_out[name]["five_year_survival"].items())
            )
            + " alive at 5 years"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cohort": {
            "dataset": "GSE96058 (SCAN-B)",
            "patients": int(len(clin)),
            "deaths": int(event.sum()),
            "median_followup_years": float(time.median()),
            "max_followup_years": float(time.max()),
            "endpoint": "overall survival",
            "complete_covariates": int(complete.sum()),
        },
        "score_correlations": scores.corr(method="spearman").round(4).to_dict(),
        "cox": table.to_dict(orient="records"),
        "interaction": interaction,
        "kaplan_meier": km_out,
    }
    out.write_text(json.dumps(payload, indent=2))
    table.to_csv(out.with_suffix(".tsv"), sep="\t", index=False)
    print(f"\nwrote {out} and {out.with_suffix('.tsv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
