"""Tests for inverted-repeat pair detection.

The central test here is :func:`test_sweep_equals_brute_force`. The production
sweep is an O(n log n) windowed scan; a brute-force O(n^2) reference computes the
same set by definition. Hypothesis generates adversarial locus layouts — zero
gaps, nested elements, shared coordinates, dense clusters — and the two must
agree exactly. An off-by-one in either binary search is caught here and nowhere
else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from dormite.irpairs import (
    IrPairParams,
    _brute_force_pairs,
    duplex_score,
    find_ir_pairs,
)
from dormite.schemas import IR_PAIR_TABLE, TE_LOCUS_TABLE


def make_loci(records: list[tuple[str, int, int, str, str]]) -> pd.DataFrame:
    """Build a minimal valid TE locus table.

    ``records`` are ``(chrom, start, length, strand, family)`` tuples.
    """
    rows = []
    for i, (chrom, start, length, strand, family) in enumerate(records):
        rows.append(
            {
                "te_id": f"te{i}",
                "chrom": chrom,
                "start": start,
                "end": start + length,
                "strand": strand,
                "repeat_name": f"{family}x",
                "repeat_class": "SINE" if family == "Alu" else "LINE",
                "repeat_family": family,
                "divergence_pct": 5.0,
                "length": length,
            }
        )
    df = pd.DataFrame(rows, columns=list(TE_LOCUS_TABLE.column_names))
    if df.empty:
        return df.astype(
            {"start": "int64", "end": "int64", "length": "int64", "divergence_pct": "float64"}
        )
    df["strand"] = pd.Categorical(df["strand"], categories=["+", "-"])
    return df[list(TE_LOCUS_TABLE.column_names)]


# Adversarial layouts: shared starts, zero gaps, nesting, dense clusters, two
# contigs, two families. Defined before first use because @given is evaluated at
# function-definition time.
locus_strategy = st.tuples(
    st.sampled_from(["chr1", "chr2"]),
    st.integers(min_value=0, max_value=20_000),  # start
    st.integers(min_value=1, max_value=1_200),  # length
    st.sampled_from(["+", "-"]),
    st.sampled_from(["Alu", "L1"]),
)


# ---------------------------------------------------------------- hand cases


def test_simple_inverted_pair_is_found() -> None:
    loci = make_loci([("chr1", 1_000, 300, "+", "Alu"), ("chr1", 2_000, 300, "-", "Alu")])
    pairs = find_ir_pairs(loci)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["te_id_a"] == "te0"
    assert row["te_id_b"] == "te1"
    # inner-edge gap: 2000 - 1300
    assert row["gap_bp"] == 700
    assert row["arm_len_min"] == 300
    assert bool(row["same_family"])


def test_same_strand_pair_is_not_inverted() -> None:
    loci = make_loci([("chr1", 1_000, 300, "+", "Alu"), ("chr1", 2_000, 300, "+", "Alu")])
    assert find_ir_pairs(loci).empty


def test_gap_beyond_max_is_rejected() -> None:
    p = IrPairParams(max_gap=500)
    loci = make_loci([("chr1", 1_000, 300, "+", "Alu"), ("chr1", 2_000, 300, "-", "Alu")])
    assert find_ir_pairs(loci, p).empty


def test_short_arm_is_rejected() -> None:
    """An arm below min_arm_len cannot nucleate an MDA5-length duplex."""
    p = IrPairParams(min_arm_len=100)
    loci = make_loci([("chr1", 1_000, 300, "+", "Alu"), ("chr1", 2_000, 50, "-", "Alu")])
    assert find_ir_pairs(loci, p).empty


def test_overlapping_elements_are_never_paired() -> None:
    """RepeatMasker splits single insertions; two fragments are not a pair."""
    loci = make_loci([("chr1", 1_000, 300, "+", "Alu"), ("chr1", 1_100, 300, "-", "Alu")])
    assert find_ir_pairs(loci).empty


def test_nested_element_is_never_paired() -> None:
    loci = make_loci([("chr1", 1_000, 900, "+", "Alu"), ("chr1", 1_200, 200, "-", "Alu")])
    assert find_ir_pairs(loci).empty


def test_mixed_family_excluded_by_default_and_allowed_on_request() -> None:
    loci = make_loci([("chr1", 1_000, 300, "+", "Alu"), ("chr1", 2_000, 300, "-", "L1")])
    assert find_ir_pairs(loci).empty

    pairs = find_ir_pairs(loci, IrPairParams(allow_mixed_family=True))
    assert len(pairs) == 1
    assert not bool(pairs.iloc[0]["same_family"])
    assert pairs.iloc[0]["family"] == "mixed"


def test_pairs_do_not_cross_contigs() -> None:
    loci = make_loci([("chr1", 1_000, 300, "+", "Alu"), ("chr2", 1_100, 300, "-", "Alu")])
    assert find_ir_pairs(loci).empty


def test_zero_gap_abutting_elements_are_paired() -> None:
    """Abutting is not overlapping: end == start gives gap 0 and must be kept."""
    loci = make_loci([("chr1", 1_000, 300, "+", "Alu"), ("chr1", 1_300, 300, "-", "Alu")])
    pairs = find_ir_pairs(loci)
    assert len(pairs) == 1
    assert pairs.iloc[0]["gap_bp"] == 0


def test_empty_input_returns_valid_empty_table() -> None:
    pairs = find_ir_pairs(make_loci([]))
    assert pairs.empty
    assert list(pairs.columns) == list(IR_PAIR_TABLE.column_names)


def test_output_obeys_schema() -> None:
    loci = make_loci(
        [
            ("chr1", 1_000, 300, "+", "Alu"),
            ("chr1", 2_000, 300, "-", "Alu"),
            ("chr1", 2_500, 300, "+", "Alu"),
        ]
    )
    IR_PAIR_TABLE.validate(find_ir_pairs(loci))


# ------------------------------------------------------------ partner capping


def _max_degree(pairs: pd.DataFrame) -> int:
    if pairs.empty:
        return 0
    deg = pd.concat([pairs["te_id_a"].astype(str), pairs["te_id_b"].astype(str)]).value_counts()
    return int(deg.max())


def test_partner_cap_bounds_degree_in_star_topology() -> None:
    """A hub element with many partners must be capped, not retained wholesale.

    This is the configuration that defeats a "top-k of either member" rule: each
    spoke's only partner is the hub, so every pair survives such a filter.
    """
    recs = [("chr1", 0, 300, "+", "Alu")]
    recs += [("chr1", 1_000 + 400 * i, 300, "-", "Alu") for i in range(12)]
    loci = make_loci(recs)

    uncapped = find_ir_pairs(loci, IrPairParams(max_partners=None))
    capped = find_ir_pairs(loci, IrPairParams(max_partners=3))

    assert _max_degree(uncapped) == 12
    assert _max_degree(capped) == 3
    assert len(capped) == 3


def test_cap_keeps_the_highest_scoring_pairs() -> None:
    """Quota is spent on best-scoring partners, nearest first."""
    recs = [("chr1", 0, 300, "+", "Alu")]
    recs += [("chr1", 1_000 + 400 * i, 300, "-", "Alu") for i in range(12)]
    loci = make_loci(recs)

    uncapped = find_ir_pairs(loci, IrPairParams(max_partners=None))
    capped = find_ir_pairs(loci, IrPairParams(max_partners=3))

    best = set(
        uncapped.sort_values(["duplex_score", "pair_id"], ascending=[False, True]).head(3)[
            "pair_id"
        ]
    )
    assert set(capped["pair_id"]) == best


def test_cap_is_order_independent() -> None:
    """Shuffling input rows must not change the capped output."""
    recs = [("chr1", int(600 * i), 300, "+" if i % 2 else "-", "Alu") for i in range(30)]
    loci = make_loci(recs)
    shuffled = loci.sample(frac=1.0, random_state=1).reset_index(drop=True)

    a = find_ir_pairs(loci, IrPairParams(max_partners=2))
    b = find_ir_pairs(shuffled, IrPairParams(max_partners=2))
    assert set(a["pair_id"]) == set(b["pair_id"])


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    records=st.lists(locus_strategy, min_size=0, max_size=30),
    k=st.integers(min_value=1, max_value=4),
)
def test_cap_degree_invariant_always_holds(
    records: list[tuple[str, int, int, str, str]], k: int
) -> None:
    """No element may ever exceed its quota, for any input layout."""
    loci = make_loci(records)
    capped = find_ir_pairs(loci, IrPairParams(max_partners=k))
    assert _max_degree(capped) <= k


# ------------------------------------------------------------- duplex scoring


def test_duplex_score_is_bounded() -> None:
    s = duplex_score([1, 300, 10_000], [0, 1_000, 50_000], [0.0, 10.0, 90.0], [True, True, False])
    assert np.all((s >= 0.0) & (s <= 1.0))


@pytest.mark.parametrize(
    ("kwargs_lo", "kwargs_hi", "label"),
    [
        ({"arm_len_min": 100}, {"arm_len_min": 300}, "longer arms score higher"),
        ({"gap_bp": 5_000}, {"gap_bp": 100}, "smaller gaps score higher"),
        ({"mean_divergence": 30.0}, {"mean_divergence": 2.0}, "less diverged scores higher"),
        ({"same_family": False}, {"same_family": True}, "same family scores higher"),
    ],
)
def test_duplex_score_monotonicity(kwargs_lo: dict, kwargs_hi: dict, label: str) -> None:
    """The four monotonicities are the only properties the score claims."""
    base = {"arm_len_min": 200, "gap_bp": 1_000, "mean_divergence": 10.0, "same_family": True}
    lo = float(duplex_score(**{**base, **kwargs_lo}))
    hi = float(duplex_score(**{**base, **kwargs_hi}))
    assert hi > lo, label


def test_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        IrPairParams(w_arm=0.5, w_gap=0.5, w_div=0.5, w_fam=0.5)


@pytest.mark.parametrize("bad", [{"max_gap": -1}, {"min_arm_len": 0}, {"max_partners": 0}])
def test_invalid_params_rejected(bad: dict) -> None:
    with pytest.raises(ValueError):
        IrPairParams(**bad)


# -------------------------------------------------- property-based equivalence


@settings(
    max_examples=400,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(
    records=st.lists(locus_strategy, min_size=0, max_size=40),
    max_gap=st.integers(min_value=0, max_value=5_000),
    min_arm_len=st.integers(min_value=1, max_value=400),
    allow_mixed=st.booleans(),
)
def test_sweep_equals_brute_force(
    records: list[tuple[str, int, int, str, str]],
    max_gap: int,
    min_arm_len: int,
    allow_mixed: bool,
) -> None:
    """The windowed sweep must return exactly the brute-force pair set.

    Run without the partner cap, which is a deliberate post-filter and therefore
    not part of the equivalence claim.
    """
    loci = make_loci(records)
    params = IrPairParams(
        max_gap=max_gap,
        min_arm_len=min_arm_len,
        allow_mixed_family=allow_mixed,
        max_partners=None,
    )

    fast = find_ir_pairs(loci, params)
    got = set(zip(fast["te_id_a"].astype(str), fast["te_id_b"].astype(str), strict=True))
    expected = _brute_force_pairs(loci, params) if not loci.empty else set()

    assert got == expected


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(records=st.lists(locus_strategy, min_size=2, max_size=25))
def test_reported_gap_matches_coordinates(records: list[tuple[str, int, int, str, str]]) -> None:
    """Every reported gap must equal the true inner-edge separation."""
    loci = make_loci(records)
    assume(not loci.empty)
    pairs = find_ir_pairs(loci, IrPairParams(max_partners=None))
    if pairs.empty:
        return
    pos = loci.set_index("te_id")[["start", "end"]]
    for r in pairs.itertuples(index=False):
        a = pos.loc[r.te_id_a]
        b = pos.loc[r.te_id_b]
        assert r.gap_bp == int(b["start"]) - int(a["end"])
        assert r.gap_bp >= 0
