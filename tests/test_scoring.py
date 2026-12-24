"""Tests for the per-sample scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dormite.schemas import SCORE_TABLE
from dormite.scoring import (
    ARREST_MARKERS,
    PROLIFERATION_MARKERS,
    adar_buffer_score,
    combine_scores,
    crosswalk_by_overlap,
    dormancy_score,
    ir_dsrna_load,
    ir_pair_member_ids,
    permutation_pvalue,
    rank_score,
    signature_score,
)


def make_counts(matrix: dict[str, dict[str, int]], feature_type: str = "gene") -> pd.DataFrame:
    rows = [
        {"feature_id": f, "feature_type": feature_type, "sample_id": s, "count": c}
        for f, per in matrix.items()
        for s, c in per.items()
    ]
    df = pd.DataFrame(rows)
    df["feature_type"] = pd.Categorical(
        df["feature_type"], categories=["te_locus", "te_subfamily", "gene"]
    )
    df["count"] = df["count"].astype("int64")
    return df


@pytest.fixture
def gene_counts() -> pd.DataFrame:
    """Two samples: 'cycling' high in proliferation, 'arrested' high in arrest."""
    rng = np.random.default_rng(1)
    background = {
        f"BG{i}": {"cycling": int(rng.integers(50, 150)), "arrested": int(rng.integers(50, 150))}
        for i in range(200)
    }
    prolif = {g: {"cycling": 3_000, "arrested": 20} for g in PROLIFERATION_MARKERS}
    arrest = {g: {"cycling": 20, "arrested": 3_000} for g in ARREST_MARKERS}
    return make_counts({**background, **prolif, **arrest})


# ------------------------------------------------------------- rank score


def test_rank_score_is_bounded_and_centred() -> None:
    counts = make_counts({f"G{i}": {"S1": i} for i in range(100)})
    res = rank_score(counts, [f"G{i}" for i in range(100)])
    # Every feature used, so the mean percentile is the mean of 1/n..1.
    assert 0.0 <= float(res.values["S1"]) <= 1.0
    assert float(res.values["S1"]) == pytest.approx(0.505, abs=1e-6)


def test_rank_score_top_features_score_high() -> None:
    counts = make_counts({f"G{i}": {"S1": i} for i in range(100)})
    high = rank_score(counts, ["G97", "G98", "G99"])
    low = rank_score(counts, ["G0", "G1", "G2"])
    assert float(high.values["S1"]) > 0.95
    assert float(low.values["S1"]) < 0.05


def test_rank_score_reports_missing_features() -> None:
    counts = make_counts({"A": {"S1": 1}, "B": {"S1": 2}})
    res = rank_score(counts, ["A", "NOT_PRESENT"])
    assert res.n_features_used == 1
    assert res.n_features_requested == 2
    assert res.missing == ("NOT_PRESENT",)


def test_rank_score_all_missing_raises() -> None:
    counts = make_counts({"A": {"S1": 1}})
    with pytest.raises(ValueError, match="none of the"):
        rank_score(counts, ["X", "Y"])


def test_rank_score_wrong_feature_type_raises() -> None:
    counts = make_counts({"A": {"S1": 1}}, feature_type="gene")
    with pytest.raises(ValueError, match="no features of type"):
        rank_score(counts, ["A"], feature_type="te_locus")


def test_rank_score_handles_ties_without_arbitrary_order() -> None:
    """A block of equal counts must receive equal ranks."""
    counts = make_counts({"A": {"S1": 0}, "B": {"S1": 0}, "C": {"S1": 10}})
    a = rank_score(counts, ["A"])
    b = rank_score(counts, ["B"])
    assert float(a.values["S1"]) == float(b.values["S1"])


def test_rank_score_is_invariant_to_library_size() -> None:
    """Scaling a sample's counts must not change its rank score."""
    base = {f"G{i}": {"S1": i + 1} for i in range(50)}
    scaled = {f"G{i}": {"S1": (i + 1) * 17} for i in range(50)}
    a = rank_score(make_counts(base), ["G40", "G45"])
    b = rank_score(make_counts(scaled), ["G40", "G45"])
    assert float(a.values["S1"]) == pytest.approx(float(b.values["S1"]))


# ------------------------------------------------------- signature scores


def test_dormancy_score_separates_arrested_from_cycling(gene_counts: pd.DataFrame) -> None:
    res = dormancy_score(gene_counts)
    assert float(res.values["arrested"]) > 0.5
    assert float(res.values["cycling"]) < -0.5


def test_dormancy_score_sign_convention(gene_counts: pd.DataFrame) -> None:
    """Positive means arrested. Getting this backwards would invert every result."""
    res = dormancy_score(gene_counts)
    assert res.values["arrested"] > res.values["cycling"]


def test_one_sided_signature_falls_back_cleanly() -> None:
    counts = make_counts({f"G{i}": {"S1": i} for i in range(50)})
    res = signature_score(counts, up=["G48", "G49"])
    assert 0.0 <= float(res.values["S1"]) <= 1.0
    assert "one-sided" in res.method


def test_adar_buffer_responds_to_sensor_expression() -> None:
    background = {f"BG{i}": {"buffered": 100, "primed": 100} for i in range(100)}
    editors = {g: {"buffered": 5_000, "primed": 50} for g in ("ADAR", "XRN1", "DHX9")}
    sensors = {g: {"buffered": 50, "primed": 5_000} for g in ("IFIH1", "DDX58", "MAVS")}
    counts = make_counts({**background, **editors, **sensors})
    res = adar_buffer_score(counts)
    assert float(res.values["buffered"]) > float(res.values["primed"])


def test_score_result_validates_against_schema(gene_counts: pd.DataFrame) -> None:
    table = dormancy_score(gene_counts).to_table()
    SCORE_TABLE.validate(table)
    assert set(table["score_name"]) == {"dormancy_score"}


def test_combine_scores_stacks(gene_counts: pd.DataFrame) -> None:
    combined = combine_scores([dormancy_score(gene_counts)])
    assert len(combined) == 2
    assert set(combined["sample_id"]) == {"cycling", "arrested"}


# --------------------------------------------------------- IR dsRNA load


def _pairs(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame([{"te_id_a": a, "te_id_b": b, "duplex_score": s} for a, b, s in rows])


def test_ir_pair_member_ids_takes_the_best_score() -> None:
    pairs = _pairs([("x", "y", 0.4), ("x", "z", 0.9)])
    got = ir_pair_member_ids(pairs)
    assert got["x"] == pytest.approx(0.9)
    assert got["y"] == pytest.approx(0.4)
    assert got["z"] == pytest.approx(0.9)


def test_ir_dsrna_load_is_a_fraction() -> None:
    counts = make_counts(
        {"ir1": {"S1": 300}, "ir2": {"S1": 200}, "plain": {"S1": 500}},
        feature_type="te_locus",
    )
    pairs = _pairs([("ir1", "ir2", 1.0)])
    res = ir_dsrna_load(counts, pairs)
    # (300 + 200) * 1.0 / 1000
    assert float(res.values["S1"]) == pytest.approx(0.5)


def test_ir_dsrna_load_is_weighted_by_duplex_score() -> None:
    counts = make_counts({"ir1": {"S1": 500}, "plain": {"S1": 500}}, feature_type="te_locus")
    pairs = _pairs([("ir1", "other", 0.4)])
    res = ir_dsrna_load(counts, pairs)
    assert float(res.values["S1"]) == pytest.approx(0.2)  # 500*0.4/1000
    unweighted = ir_dsrna_load(counts, pairs, weighted=False)
    assert float(unweighted.values["S1"]) == pytest.approx(0.5)


def test_ir_dsrna_load_separates_composition_from_magnitude() -> None:
    """The point of the ratio: doubling all TE output must not move the score.

    If this test fails the score has become a restatement of total TE
    expression, which is already-known biology and answers nothing.
    """
    low = make_counts({"ir1": {"S1": 100}, "plain": {"S1": 100}}, feature_type="te_locus")
    high = make_counts({"ir1": {"S1": 1_000}, "plain": {"S1": 1_000}}, feature_type="te_locus")
    pairs = _pairs([("ir1", "other", 1.0)])
    assert float(ir_dsrna_load(low, pairs).values["S1"]) == pytest.approx(
        float(ir_dsrna_load(high, pairs).values["S1"])
    )


def test_ir_dsrna_load_detects_composition_shift() -> None:
    counts = make_counts(
        {"ir1": {"shifted": 900, "flat": 100}, "plain": {"shifted": 100, "flat": 900}},
        feature_type="te_locus",
    )
    pairs = _pairs([("ir1", "other", 1.0)])
    res = ir_dsrna_load(counts, pairs)
    assert float(res.values["shifted"]) > float(res.values["flat"])


def test_ir_dsrna_load_raises_on_identifier_mismatch() -> None:
    """Silent zero here would look like a real biological result."""
    counts = make_counts({"L1FLnI_10p11.22u": {"S1": 100}}, feature_type="te_locus")
    pairs = _pairs([("AluSx1|chr1:1-300|+", "AluJb|chr1:900-1200|-", 0.8)])
    with pytest.raises(ValueError, match="no count-table locus identifiers matched"):
        ir_dsrna_load(counts, pairs)


def test_ir_dsrna_load_uses_id_map() -> None:
    counts = make_counts({"quantA": {"S1": 500}, "quantB": {"S1": 500}}, feature_type="te_locus")
    pairs = _pairs([("annA", "annOther", 1.0)])
    res = ir_dsrna_load(counts, pairs, id_map={"quantA": "annA"})
    assert float(res.values["S1"]) == pytest.approx(0.5)


def test_ir_dsrna_load_without_te_loci_raises() -> None:
    counts = make_counts({"GENE": {"S1": 10}}, feature_type="gene")
    with pytest.raises(ValueError, match="no te_locus features"):
        ir_dsrna_load(counts, _pairs([("a", "b", 1.0)]))


def test_ir_dsrna_load_empty_pairs_raises() -> None:
    counts = make_counts({"x": {"S1": 10}}, feature_type="te_locus")
    with pytest.raises(ValueError, match="nothing to score"):
        ir_dsrna_load(counts, pd.DataFrame(columns=["te_id_a", "te_id_b", "duplex_score"]))


# ------------------------------------------------------------- crosswalk


def _te_loci(rows: list[tuple[str, str, int, int]]) -> pd.DataFrame:
    return pd.DataFrame([{"te_id": i, "chrom": c, "start": s, "end": e} for i, c, s, e in rows])


def test_crosswalk_matches_on_reciprocal_overlap() -> None:
    quant = pd.DataFrame(
        {"feature_id": ["q1"], "chrom": ["chr1"], "start": [1_000], "end": [1_300]}
    )
    ann = _te_loci([("AluSx1|chr1:1000-1300|+", "chr1", 1_000, 1_300)])
    assert crosswalk_by_overlap(quant, ann) == {"q1": "AluSx1|chr1:1000-1300|+"}


def test_crosswalk_rejects_a_short_element_inside_a_long_one() -> None:
    """Containment is not identity; reciprocal overlap is what guards this."""
    quant = pd.DataFrame(
        {"feature_id": ["q1"], "chrom": ["chr1"], "start": [1_000], "end": [7_000]}
    )
    ann = _te_loci([("AluSx1|chr1:1000-1300|+", "chr1", 1_000, 1_300)])
    assert crosswalk_by_overlap(quant, ann) == {}


def test_crosswalk_picks_the_best_of_several_overlaps() -> None:
    quant = pd.DataFrame(
        {"feature_id": ["q1"], "chrom": ["chr1"], "start": [1_000], "end": [1_300]}
    )
    ann = _te_loci(
        [
            ("poor", "chr1", 1_250, 1_900),
            ("good", "chr1", 1_010, 1_290),
        ]
    )
    assert crosswalk_by_overlap(quant, ann)["q1"] == "good"


def test_crosswalk_requires_coordinates() -> None:
    with pytest.raises(ValueError, match="missing column"):
        crosswalk_by_overlap(pd.DataFrame({"feature_id": ["q1"]}), _te_loci([]))


def test_crosswalk_empty_inputs() -> None:
    quant = pd.DataFrame(
        {
            "feature_id": [],
            "chrom": [],
            "start": pd.Series(dtype="int64"),
            "end": pd.Series(dtype="int64"),
        }
    )
    assert crosswalk_by_overlap(quant, _te_loci([("a", "chr1", 1, 2)])) == {}


# ------------------------------------------------------------ permutation


def test_permutation_null_is_centred_for_random_features() -> None:
    rng = np.random.default_rng(5)
    counts = make_counts({f"G{i}": {"S1": int(rng.integers(1, 1_000))} for i in range(400)})
    picks = [f"G{i}" for i in range(0, 40)]
    res = permutation_pvalue(counts, picks, n_permutations=200, seed=1, match_expression=False)
    assert len(res) == 1
    assert res["p_empirical"].iloc[0] > 0.05


def test_permutation_detects_a_genuinely_high_set() -> None:
    counts = make_counts({f"G{i}": {"S1": i} for i in range(400)})
    top = [f"G{i}" for i in range(380, 400)]
    res = permutation_pvalue(counts, top, n_permutations=500, seed=2, match_expression=False)
    assert res["p_empirical"].iloc[0] < 0.01
    assert res["observed"].iloc[0] > res["null_mean"].iloc[0]


def test_permutation_pvalue_is_never_zero() -> None:
    """The (r + 1) / (n + 1) correction keeps the p-value reportable."""
    counts = make_counts({f"G{i}": {"S1": i} for i in range(200)})
    res = permutation_pvalue(
        counts,
        [f"G{i}" for i in range(190, 200)],
        n_permutations=50,
        seed=3,
        match_expression=False,
    )
    assert res["p_empirical"].iloc[0] >= 1 / 51


def test_permutation_is_reproducible_given_a_seed() -> None:
    counts = make_counts({f"G{i}": {"S1": i} for i in range(200)})
    picks = [f"G{i}" for i in range(50, 70)]
    a = permutation_pvalue(counts, picks, n_permutations=100, seed=7)
    b = permutation_pvalue(counts, picks, n_permutations=100, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_expression_matched_null_differs_from_unmatched() -> None:
    """Matching is what stops any highly-expressed set looking significant."""
    counts = make_counts({f"G{i}": {"S1": i, "S2": i + 1} for i in range(400)})
    picks = [f"G{i}" for i in range(360, 400)]
    matched = permutation_pvalue(counts, picks, n_permutations=200, seed=4, match_expression=True)
    unmatched = permutation_pvalue(
        counts, picks, n_permutations=200, seed=4, match_expression=False
    )
    assert matched["null_mean"].iloc[0] > unmatched["null_mean"].iloc[0]


# --- scoring from a normalised expression matrix ---------------------------
#
# Public cohorts almost always distribute normalised values (log2 FPKM, TPM,
# microarray intensity) rather than raw counts, and those values are floats and
# may be negative. The rank-based scores need only an ordering within a sample,
# so they are well defined on such a matrix; these tests pin that contract down.


def _wide_matrix() -> pd.DataFrame:
    rng = np.random.default_rng(20240617)
    genes = list(ARREST_MARKERS) + list(PROLIFERATION_MARKERS)
    data = rng.normal(loc=4.0, scale=2.0, size=(len(genes), 8))
    return pd.DataFrame(data, index=genes, columns=[f"S{i}" for i in range(8)])


def test_dormancy_score_accepts_a_wide_expression_matrix() -> None:
    wide = _wide_matrix()
    result = dormancy_score(wide)
    assert result.n_features_used == len(ARREST_MARKERS) + len(PROLIFERATION_MARKERS)
    assert len(result.values) == wide.shape[1]
    assert np.all(np.isfinite(result.values))


def test_wide_matrix_scoring_tolerates_negative_values() -> None:
    """log2 ratios and centred microarray data go below zero; counts never do."""
    wide = _wide_matrix() - 6.0
    assert (wide.to_numpy() < 0).any()
    result = dormancy_score(wide)
    assert np.all(np.isfinite(result.values))


def test_wide_matrix_scoring_is_invariant_to_monotone_rescaling() -> None:
    """Rank-based scores must not care which monotone transform produced the values."""
    wide = _wide_matrix()
    baseline = dormancy_score(wide).values
    rescaled = dormancy_score(np.exp2(wide)).values
    np.testing.assert_allclose(baseline, rescaled, rtol=0, atol=1e-12)


def test_wide_matrix_and_equivalent_long_table_agree() -> None:
    """The two input shapes are two spellings of the same data."""
    wide = _wide_matrix().round().astype(int).clip(lower=0)
    long = wide.stack().reset_index()
    long.columns = ["feature_id", "sample_id", "count"]
    long["feature_type"] = "gene"
    np.testing.assert_allclose(
        dormancy_score(wide).values, dormancy_score(long).values, rtol=0, atol=1e-12
    )


def test_non_numeric_matrix_is_rejected_with_a_useful_message() -> None:
    wide = _wide_matrix()
    wide.insert(0, "description", "some annotation column")
    with pytest.raises(ValueError, match="not numeric"):
        dormancy_score(wide)


def test_empty_matrix_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        dormancy_score(pd.DataFrame())
