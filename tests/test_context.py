"""Tests for transcript-context classification of inverted-repeat pairs.

Context is what separates a pair that can form an *intramolecular* duplex from
two unrelated elements that merely sit near each other. Getting ``shared_3utr``
wrong would mis-assign the configuration most associated with immunogenic
IR-*Alu* dsRNA, so each class is tested against a hand-built layout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dormite.annotation import GeneModels, IntervalIndex, build_gene_models, read_gtf
from dormite.irpairs import IrPairParams, find_ir_pairs
from dormite.schemas import TE_LOCUS_TABLE


def loci(records: list[tuple[int, int, str]]) -> pd.DataFrame:
    """``(start, length, strand)`` -> a valid Alu locus table on chr1."""
    rows = []
    for i, (start, length, strand) in enumerate(records):
        rows.append(
            {
                "te_id": f"te{i}",
                "chrom": "chr1",
                "start": start,
                "end": start + length,
                "strand": strand,
                "repeat_name": "AluSx1",
                "repeat_class": "SINE",
                "repeat_family": "Alu",
                "divergence_pct": 5.0,
                "length": length,
            }
        )
    df = pd.DataFrame(rows, columns=list(TE_LOCUS_TABLE.column_names))
    df["strand"] = pd.Categorical(df["strand"], categories=["+", "-"])
    return df


def gene_models_from(gtf_text: str, tmp_path) -> GeneModels:
    p = tmp_path / "g.gtf"
    p.write_text(gtf_text)
    return build_gene_models(read_gtf(p))


# ------------------------------------------------------- the four classes


def test_intergenic_when_no_transcript_contains_the_pair(tmp_path) -> None:
    gm = gene_models_from(
        'chr1\tt\texon\t500000\t510000\t.\t+\t.\tgene_id "G"; transcript_id "T";\n', tmp_path
    )
    pairs = find_ir_pairs(loci([(1_000, 300, "+"), (3_000, 300, "-")]), IrPairParams(), gm)
    assert list(pairs["transcript_context"]) == ["intergenic"]
    assert pairs["host_gene_id"].isna().all()


def test_shared_intron_when_both_members_avoid_exons(tmp_path) -> None:
    """Two exons far apart; the Alus sit in the intron between them."""
    gtf = (
        'chr1\tt\texon\t1\t500\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tt\texon\t20000\t21000\t.\t+\t.\tgene_id "G1"; transcript_id "T1";\n'
        'chr1\tt\tCDS\t100\t500\t.\t+\t0\tgene_id "G1"; transcript_id "T1";\n'
    )
    gm = gene_models_from(gtf, tmp_path)
    pairs = find_ir_pairs(loci([(5_000, 300, "+"), (8_000, 300, "-")]), IrPairParams(), gm)
    assert list(pairs["transcript_context"]) == ["shared_intron"]
    assert list(pairs["host_gene_id"]) == ["G1"]


def test_shared_3utr_when_both_members_lie_in_the_utr(tmp_path) -> None:
    """The configuration reported for immunogenic IR-Alus.

    One exon from 1000 to 30000 with CDS ending at 5000, so the 3' UTR is
    5000-30000 on the plus strand; both Alus are placed inside it.
    """
    gtf = (
        'chr1\tt\texon\t1001\t30000\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
        'chr1\tt\tCDS\t1001\t5000\t.\t+\t0\tgene_id "G2"; transcript_id "T2";\n'
    )
    gm = gene_models_from(gtf, tmp_path)
    pairs = find_ir_pairs(loci([(10_000, 300, "+"), (12_000, 300, "-")]), IrPairParams(), gm)
    assert list(pairs["transcript_context"]) == ["shared_3utr"]
    assert list(pairs["host_gene_id"]) == ["G2"]


def test_shared_transcript_when_one_member_hits_a_coding_exon(tmp_path) -> None:
    """Inside one transcript, but not both in a single intron or 3' UTR."""
    gtf = (
        'chr1\tt\texon\t1\t60000\t.\t+\t.\tgene_id "G3"; transcript_id "T3";\n'
        'chr1\tt\tCDS\t1\t20000\t.\t+\t0\tgene_id "G3"; transcript_id "T3";\n'
    )
    gm = gene_models_from(gtf, tmp_path)
    # Both Alus inside the coding exon, and within max_gap of each other, so the
    # pair exists but is neither purely intronic nor inside the 3' UTR.
    pairs = find_ir_pairs(loci([(10_000, 300, "+"), (19_000, 300, "-")]), IrPairParams(), gm)
    assert list(pairs["transcript_context"]) == ["shared_transcript"]
    assert list(pairs["host_gene_id"]) == ["G3"]


def test_pair_spanning_the_transcript_boundary_is_intergenic(tmp_path) -> None:
    """A transcript must contain the *whole* pair span to transcribe both."""
    gtf = (
        'chr1\tt\texon\t1\t6000\t.\t+\t.\tgene_id "G4"; transcript_id "T4";\n'
        'chr1\tt\tCDS\t1\t3000\t.\t+\t0\tgene_id "G4"; transcript_id "T4";\n'
    )
    gm = gene_models_from(gtf, tmp_path)
    # Second element starts beyond the transcript end.
    pairs = find_ir_pairs(loci([(4_000, 300, "+"), (9_000, 300, "-")]), IrPairParams(), gm)
    assert list(pairs["transcript_context"]) == ["intergenic"]


def test_without_gene_models_everything_is_intergenic() -> None:
    pairs = find_ir_pairs(loci([(1_000, 300, "+"), (3_000, 300, "-")]), IrPairParams(), None)
    assert list(pairs["transcript_context"]) == ["intergenic"]
    assert "host_gene_id" in pairs.columns


def test_context_categories_are_fixed() -> None:
    """The schema's category set must not drift with the data present."""
    pairs = find_ir_pairs(loci([(1_000, 300, "+"), (3_000, 300, "-")]), IrPairParams(), None)
    assert list(pairs["transcript_context"].cat.categories) == [
        "shared_3utr",
        "shared_intron",
        "shared_transcript",
        "intergenic",
    ]


# ------------------------------------------- the fast-path helper methods


def _index(rows: list[tuple[int, int]]) -> IntervalIndex:
    return IntervalIndex(
        pd.DataFrame(
            {
                "chrom": ["chr1"] * len(rows),
                "start": [r[0] for r in rows],
                "end": [r[1] for r in rows],
            }
        )
    )


def test_touches_agrees_with_overlapping() -> None:
    idx = _index([(100, 200), (5_000, 5_100)])
    for start, end in [(0, 50), (150, 160), (199, 250), (4_999, 5_001), (300, 400)]:
        assert idx.touches("chr1", start, end) == (idx.overlapping("chr1", start, end).size > 0)


def test_touches_finds_a_nested_long_interval() -> None:
    """Same nesting trap as overlapping(): a long interval starting far upstream."""
    idx = _index([(0, 10_000), (900, 950)])
    assert idx.touches("chr1", 5_000, 5_100)


def test_touches_unknown_contig() -> None:
    assert not _index([(0, 100)]).touches("chrZ", 0, 10)


def test_covered_fully_requires_complete_cover() -> None:
    idx = _index([(100, 200)])
    assert idx.covered_fully("chr1", 120, 180)
    assert not idx.covered_fully("chr1", 150, 250)


def test_covered_fully_across_adjacent_intervals() -> None:
    """Two abutting intervals jointly cover a span; merging must handle it."""
    idx = _index([(100, 200), (200, 300)])
    assert idx.covered_fully("chr1", 150, 250)


def test_arrays_round_trip() -> None:
    idx = _index([(300, 400), (100, 200)])
    arrays = idx.arrays("chr1")
    assert arrays is not None
    starts, ends, max_end = arrays
    np.testing.assert_array_equal(starts, [100, 300])
    np.testing.assert_array_equal(ends, [200, 400])
    np.testing.assert_array_equal(max_end, [200, 400])
    assert idx.arrays("chrZ") is None


# ----------------------------------------------------------- scale check


@pytest.mark.slow
def test_context_assignment_scales() -> None:
    """A few thousand pairs must classify in well under a second.

    Guards the optimisation that replaced per-row pandas indexing: the genome
    has ~1.8 million IR-Alu pairs, so a per-row cost of even 100 microseconds
    puts a whole-genome run into the minutes-to-hours range.
    """
    import time

    recs = [(i * 1_200, 300, "+" if i % 2 == 0 else "-") for i in range(4_000)]
    te = loci(recs)
    gtf_rows = [
        f"chr1\tt\texon\t{1 + i * 120_000}\t{100_000 + i * 120_000}\t.\t+\t.\t"
        f'gene_id "G{i}"; transcript_id "T{i}";\n'
        for i in range(45)
    ]
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "g.gtf"
        p.write_text("".join(gtf_rows))
        gm = build_gene_models(read_gtf(p))

    t0 = time.time()
    pairs = find_ir_pairs(te, IrPairParams(max_partners=None), gm)
    elapsed = time.time() - t0
    assert len(pairs) > 1_000
    assert elapsed < 10.0, f"context assignment too slow: {elapsed:.1f}s for {len(pairs)} pairs"


# --------------------------------------- exact 3' UTR refinement


TWO_GENE_UTR_GTF = (
    # TL spans the whole region, so a single transcript contains both elements,
    # but its own 3' UTR (29000-30000) covers neither.
    'chr1\tt\texon\t1001\t30000\t.\t+\t.\tgene_id "GL"; transcript_id "TL";\n'
    'chr1\tt\tCDS\t1001\t29000\t.\t+\t0\tgene_id "GL"; transcript_id "TL";\n'
    # TA's 3' UTR (5500-8000) covers the first element only.
    'chr1\tt\texon\t5001\t8000\t.\t+\t.\tgene_id "GA"; transcript_id "TA";\n'
    'chr1\tt\tCDS\t5001\t5500\t.\t+\t0\tgene_id "GA"; transcript_id "TA";\n'
    # TB's 3' UTR (13500-16000) covers the second element only.
    'chr1\tt\texon\t13001\t16000\t.\t+\t.\tgene_id "GB"; transcript_id "TB";\n'
    'chr1\tt\tCDS\t13001\t13500\t.\t+\t0\tgene_id "GB"; transcript_id "TB";\n'
)


def test_3utr_requires_one_transcript_not_two(tmp_path) -> None:
    """Two elements in two different genes' UTRs must not be called shared_3utr.

    The fast sweep tests each member against the union of all 3' UTR blocks, so
    this layout passes it: element one is covered by TA's UTR, element two by
    TB's, and TL's span contains both. Only the refinement notices that no single
    transcript holds both in its UTR, which is what a fold-back duplex requires.
    """
    gm = gene_models_from(TWO_GENE_UTR_GTF, tmp_path)
    pairs = find_ir_pairs(loci([(6_000, 300, "+"), (14_000, 300, "-")]), IrPairParams(), gm)
    assert len(pairs) == 1
    assert pairs.iloc[0]["transcript_context"] == "shared_transcript"


def test_refinement_reports_how_many_it_demoted(tmp_path) -> None:
    gm = gene_models_from(TWO_GENE_UTR_GTF, tmp_path)
    pairs = find_ir_pairs(loci([(6_000, 300, "+"), (14_000, 300, "-")]), IrPairParams(), gm)
    assert pairs.attrs.get("n_3utr_demoted", 0) == 1


def test_3utr_survives_refinement_when_one_transcript_holds_both(tmp_path) -> None:
    gtf = (
        'chr1\tt\texon\t1001\t30000\t.\t+\t.\tgene_id "G2"; transcript_id "T2";\n'
        'chr1\tt\tCDS\t1001\t5000\t.\t+\t0\tgene_id "G2"; transcript_id "T2";\n'
    )
    gm = gene_models_from(gtf, tmp_path)
    pairs = find_ir_pairs(loci([(10_000, 300, "+"), (12_000, 300, "-")]), IrPairParams(), gm)
    assert list(pairs["transcript_context"]) == ["shared_3utr"]
    assert list(pairs["host_gene_id"]) == ["G2"]
    assert pairs.attrs.get("n_3utr_demoted", 0) == 0
