"""Tests for differential expression.

The substantive tests simulate negative-binomial counts with known fold changes
and check that the method recovers them and controls the false discovery rate.
A DE implementation that is not checked against simulated truth is an untested
claim about every result it produces.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dormite.de import (
    benjamini_hochberg,
    differential_expression,
    estimate_dispersions,
    export_for_deseq2,
    median_of_ratios_size_factors,
)
from dormite.quant import to_wide


def simulate(
    *,
    n_genes: int = 600,
    n_te: int = 200,
    n_per_group: int = 5,
    lfc_genes: float = 0.0,
    te_lfc: float = 1.5,
    frac_changed: float = 0.1,
    dispersion: float = 0.1,
    depth_factor: tuple[float, ...] | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """Simulate a joint gene + TE count table with known truth.

    Returns ``(counts, sample_table, truly_changed_feature_ids)``.
    """
    rng = np.random.default_rng(seed)
    samples = [f"ctrl{i}" for i in range(n_per_group)] + [f"treat{i}" for i in range(n_per_group)]
    is_treat = np.array([s.startswith("treat") for s in samples])

    depth = np.ones(len(samples)) if depth_factor is None else np.asarray(depth_factor, dtype=float)

    rows = []
    changed: set[str] = set()

    def emit(fid: str, ftype: str, base: float, lfc: float) -> None:
        mu = base * depth * np.where(is_treat, 2.0**lfc, 1.0)
        # NB via gamma-Poisson
        shape = 1.0 / dispersion
        lam = rng.gamma(shape=shape, scale=mu / shape)
        counts = rng.poisson(lam)
        for s, c in zip(samples, counts, strict=True):
            rows.append({"feature_id": fid, "feature_type": ftype, "sample_id": s, "count": int(c)})

    for i in range(n_genes):
        base = float(rng.uniform(40, 2_000))
        lfc = lfc_genes if rng.uniform() < frac_changed else 0.0
        if lfc:
            changed.add(f"GENE{i}")
        emit(f"GENE{i}", "gene", base, lfc)

    for i in range(n_te):
        base = float(rng.uniform(20, 400))
        lfc = te_lfc if rng.uniform() < frac_changed else 0.0
        if lfc:
            changed.add(f"TE{i}")
        emit(f"TE{i}", "te_locus", base, lfc)

    counts = pd.DataFrame(rows)
    counts["feature_type"] = pd.Categorical(
        counts["feature_type"], categories=["te_locus", "te_subfamily", "gene"]
    )
    counts["count"] = counts["count"].astype("int64")
    sample_table = pd.DataFrame(
        {"sample_id": samples, "condition": ["treat" if t else "ctrl" for t in is_treat]}
    )
    return counts, sample_table, changed


# ------------------------------------------------------------ size factors


def test_size_factors_recover_known_depth() -> None:
    """A 3x deeper library must get roughly a 3x size factor."""
    depth = (1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 3.0)
    counts, samples, _ = simulate(depth_factor=depth, te_lfc=0.0, frac_changed=0.0, seed=1)
    sf = median_of_ratios_size_factors(to_wide(counts))
    ratio = (
        sf[[s for s in sf.index if s.startswith("treat")]].mean()
        / sf[[s for s in sf.index if s.startswith("ctrl")]].mean()
    )
    assert ratio == pytest.approx(3.0, rel=0.1)


def test_size_factors_are_centred() -> None:
    counts, _, _ = simulate(seed=2)
    sf = median_of_ratios_size_factors(to_wide(counts))
    assert float(np.exp(np.mean(np.log(sf.to_numpy())))) == pytest.approx(1.0, rel=1e-9)


def test_size_factors_need_enough_complete_features() -> None:
    wide = pd.DataFrame({"S1": [0, 5], "S2": [3, 0]}, index=["a", "b"])
    with pytest.raises(ValueError, match="non-zero in every sample"):
        median_of_ratios_size_factors(wide)


def test_gene_restricted_normalisation_resists_global_te_shift() -> None:
    """The central normalisation argument, tested.

    When every TE rises in the treated group, size factors estimated on TE
    features absorb the change and the shift disappears. Estimated on genes, it
    survives. Getting this wrong silently deletes the main finding.
    """
    counts, samples, _ = simulate(
        n_genes=500, n_te=300, te_lfc=1.0, frac_changed=1.0, lfc_genes=0.0, seed=3
    )
    wide = to_wide(counts)
    gene_ids = pd.Index([f"GENE{i}" for i in range(500)])
    te_ids = pd.Index([f"TE{i}" for i in range(300)])

    sf_genes = median_of_ratios_size_factors(wide, reference_features=gene_ids)
    sf_tes = median_of_ratios_size_factors(wide, reference_features=te_ids)

    treat = [s for s in wide.columns if s.startswith("treat")]
    ctrl = [s for s in wide.columns if s.startswith("ctrl")]

    # Gene-based factors should be near 1 for both groups (genes unchanged).
    assert sf_genes[treat].mean() / sf_genes[ctrl].mean() == pytest.approx(1.0, rel=0.1)
    # TE-based factors absorb the TE increase instead.
    assert sf_tes[treat].mean() / sf_tes[ctrl].mean() > 1.5


# ------------------------------------------------------------- dispersions


def test_dispersion_recovers_simulated_value() -> None:
    counts, _, _ = simulate(dispersion=0.2, frac_changed=0.0, n_per_group=8, seed=4)
    wide = to_wide(counts)
    sf = median_of_ratios_size_factors(wide)
    disp = estimate_dispersions(wide, sf, shrink=1.0)
    assert float(np.median(disp["dispersion"])) == pytest.approx(0.2, rel=0.5)


def test_dispersion_shrinkage_reduces_spread() -> None:
    """Shrinkage is what makes a small-replicate Wald test honest."""
    counts, _, _ = simulate(n_per_group=3, dispersion=0.15, frac_changed=0.0, seed=5)
    wide = to_wide(counts)
    sf = median_of_ratios_size_factors(wide)
    loose = estimate_dispersions(wide, sf, shrink=1.0)
    tight = estimate_dispersions(wide, sf, shrink=0.0)
    assert tight["dispersion"].std() < loose["dispersion"].std()


def test_dispersion_rejects_bad_shrink() -> None:
    counts, _, _ = simulate(n_genes=50, n_te=10, seed=6)
    wide = to_wide(counts)
    sf = median_of_ratios_size_factors(wide)
    with pytest.raises(ValueError, match="between 0 and 1"):
        estimate_dispersions(wide, sf, shrink=1.5)


# --------------------------------------------------------------------- BH


def test_bh_matches_hand_calculation() -> None:
    p = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    adj = benjamini_hochberg(p)
    # p * n / rank, then enforced monotone: 0.05, 0.05, 0.05, 0.05, 0.05
    np.testing.assert_allclose(adj, [0.05, 0.05, 0.05, 0.05, 0.05])


def test_bh_is_monotone() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(size=500)
    adj = benjamini_hochberg(p)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-12)


def test_bh_excludes_nan_from_the_denominator() -> None:
    """A failed fit must not cost power from the features that did fit."""
    with_nan = benjamini_hochberg(np.array([0.001, np.nan, np.nan, np.nan]))
    without = benjamini_hochberg(np.array([0.001]))
    assert with_nan[0] == pytest.approx(without[0])
    assert np.isnan(with_nan[1])


def test_bh_all_nan() -> None:
    assert np.all(np.isnan(benjamini_hochberg(np.array([np.nan, np.nan]))))


# ------------------------------------------------------- end-to-end testing


def test_de_recovers_simulated_te_increase() -> None:
    counts, samples, changed = simulate(te_lfc=1.5, frac_changed=0.15, seed=7)
    res = differential_expression(
        counts, samples, condition_col="condition", reference_level="ctrl", test_level="treat"
    )
    sig = res.significant(alpha=0.05)
    called = set(sig["feature_id"])

    changed_te = {f for f in changed if f.startswith("TE")}
    recovered = changed_te & called
    # Power check: most genuinely changed TE loci must be found.
    assert len(recovered) / max(len(changed_te), 1) > 0.6
    # Direction must be right.
    te_sig = sig[sig["feature_id"].isin(changed_te)]
    assert (te_sig["log2_fold_change"] > 0).mean() > 0.9


def test_de_fold_changes_are_accurate() -> None:
    counts, samples, changed = simulate(
        te_lfc=2.0, frac_changed=0.2, dispersion=0.05, n_per_group=8, seed=8
    )
    res = differential_expression(
        counts, samples, condition_col="condition", reference_level="ctrl", test_level="treat"
    )
    t = res.table.set_index("feature_id")
    changed_te = [f for f in changed if f.startswith("TE")]
    observed = t.loc[changed_te, "log2_fold_change"].median()
    assert float(observed) == pytest.approx(2.0, abs=0.3)


def test_de_controls_false_discoveries_under_the_null() -> None:
    """With no true changes, discoveries at 5% FDR must be rare."""
    counts, samples, changed = simulate(
        te_lfc=0.0, lfc_genes=0.0, frac_changed=0.0, n_per_group=6, seed=9
    )
    assert not changed
    res = differential_expression(
        counts, samples, condition_col="condition", reference_level="ctrl", test_level="treat"
    )
    n_sig = len(res.significant(alpha=0.05))
    assert n_sig <= 0.05 * res.n_features


def test_de_reports_the_normalisation_basis() -> None:
    """A result must carry how it was normalised, or it cannot be reviewed."""
    counts, samples, _ = simulate(seed=10)
    res = differential_expression(
        counts, samples, condition_col="condition", reference_level="ctrl", test_level="treat"
    )
    assert "gene features" in res.reference_features_used
    assert res.contrast == "treat vs ctrl"


def test_de_falls_back_when_too_few_genes() -> None:
    counts, samples, _ = simulate(n_genes=0, n_te=200, seed=11)
    res = differential_expression(
        counts, samples, condition_col="condition", reference_level="ctrl", test_level="treat"
    )
    assert "too few gene features" in res.reference_features_used


def test_de_keeps_both_feature_types_in_the_table() -> None:
    counts, samples, _ = simulate(seed=12)
    res = differential_expression(
        counts, samples, condition_col="condition", reference_level="ctrl", test_level="treat"
    )
    assert set(res.table["feature_type"]) == {"gene", "te_locus"}


def test_de_zero_count_features_are_not_tested() -> None:
    counts, samples, _ = simulate(n_genes=100, n_te=20, seed=13)
    zero = pd.DataFrame(
        [
            {"feature_id": "TE_zero", "feature_type": "te_locus", "sample_id": s, "count": 0}
            for s in samples["sample_id"]
        ]
    )
    zero["feature_type"] = pd.Categorical(
        zero["feature_type"], categories=["te_locus", "te_subfamily", "gene"]
    )
    zero["count"] = zero["count"].astype("int64")
    allc = pd.concat([counts, zero], ignore_index=True)
    res = differential_expression(
        allc, samples, condition_col="condition", reference_level="ctrl", test_level="treat"
    )
    row = res.table.set_index("feature_id").loc["TE_zero"]
    assert np.isnan(row["pvalue"])


def test_de_missing_sample_raises() -> None:
    counts, samples, _ = simulate(n_genes=50, n_te=10, seed=14)
    with pytest.raises(ValueError, match="missing"):
        differential_expression(
            counts,
            samples.iloc[:3],
            condition_col="condition",
            reference_level="ctrl",
            test_level="treat",
        )


def test_de_unknown_condition_column_raises() -> None:
    counts, samples, _ = simulate(n_genes=50, n_te=10, seed=15)
    with pytest.raises(ValueError, match="no column"):
        differential_expression(
            counts, samples, condition_col="nope", reference_level="ctrl", test_level="treat"
        )


def test_de_absent_test_level_raises() -> None:
    """Naming a level that is not in the sample table must fail loudly.

    Five control samples survive the filter, so the count check passes and the
    single-level check is what fires; the error names the levels actually found,
    which is what the user needs to fix the call.
    """
    counts, samples, _ = simulate(n_genes=50, n_te=10, seed=16)
    with pytest.raises(ValueError, match="only one condition level"):
        differential_expression(
            counts,
            samples,
            condition_col="condition",
            reference_level="ctrl",
            test_level="absent_level",
        )


def test_de_too_few_samples_raises() -> None:
    """Both levels present but only one sample total."""
    counts, samples, _ = simulate(n_genes=50, n_te=10, n_per_group=1, seed=16)
    one = samples.iloc[[0]]
    sub = counts[counts["sample_id"].isin(one["sample_id"])]
    with pytest.raises(ValueError, match="at least two samples"):
        differential_expression(
            sub,
            one,
            condition_col="condition",
            reference_level="ctrl",
            test_level="treat",
        )


def test_export_for_deseq2_writes_both_files(tmp_path) -> None:
    counts, samples, _ = simulate(n_genes=60, n_te=20, seed=17)
    paths = export_for_deseq2(counts, samples, str(tmp_path / "export"))
    cm = pd.read_csv(paths["counts"], sep="\t", index_col=0)
    cd = pd.read_csv(paths["coldata"], sep="\t", index_col=0)
    assert cm.shape[1] == len(samples)
    assert list(cm.columns) == list(cd.index)
