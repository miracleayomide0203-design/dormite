"""Tests for RepeatMasker and GTF parsing, and for interval indexing.

The coordinate-conversion tests are the important ones. RepeatMasker and GTF are
both 1-based inclusive; everything downstream is 0-based half-open. If that
conversion is wrong, every overlap, gap and length in the package is wrong by
one, and nothing else in the suite would notice.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from dormite.annotation import (
    DEFAULT_EXCLUDED_CLASSES,
    IntervalIndex,
    annotate_exon_overlap,
    build_gene_models,
    parse_repeatmasker_out,
    read_gtf,
)
from dormite.schemas import TE_LOCUS_TABLE, SchemaError

RM_HEADER = """   SW   perc perc perc  query      position in query           matching       repeat              position in repeat
score   div. del. ins.  sequence   begin  end    (left)   repeat         class/family     begin  end    (left)   ID

"""

# Columns: score div del ins query begin end (left) strand name class/family rb re (rl) id
RM_BODY = """  463   1.3  0.6  1.7  chr1   10001  10300 (248945954) +  AluSx1   SINE/Alu        1  300  (0)   1
  512   8.0  0.0  0.0  chr1   20001  20300 (248935954) C  AluJb    SINE/Alu        1  300  (0)   2
 1100  12.5  1.0  0.5  chr1   30001  36000 (248919954) +  L1HS     LINE/L1         1 6000  (0)   3
  210  30.0  0.0  0.0  chr1   40001  40050 (248915954) +  (TAACCC)n Simple_repeat   1   50  (0)   4
  180  25.0  0.0  0.0  chr2   50001  50400 (242143000) C  AluY     SINE/Alu        1  400  (0)   5
"""


@pytest.fixture
def rm_file(tmp_path: Path) -> Path:
    p = tmp_path / "test.out"
    p.write_text(RM_HEADER + RM_BODY)
    return p


@pytest.fixture
def rm_file_gz(tmp_path: Path) -> Path:
    p = tmp_path / "test.out.gz"
    with gzip.open(p, "wt") as fh:
        fh.write(RM_HEADER + RM_BODY)
    return p


# ------------------------------------------------------- RepeatMasker parsing


def test_parse_produces_valid_locus_table(rm_file: Path) -> None:
    df = parse_repeatmasker_out(rm_file)
    TE_LOCUS_TABLE.validate(df)
    # The simple repeat is excluded by default; four elements remain.
    assert len(df) == 4
    assert set(df["repeat_class"]) == {"SINE", "LINE"}


def test_coordinates_convert_to_zero_based_half_open(rm_file: Path) -> None:
    """RepeatMasker 10001-10300 (1-based inclusive) is 10000-10300 half-open."""
    df = parse_repeatmasker_out(rm_file)
    alu = df[df["repeat_name"] == "AluSx1"].iloc[0]
    assert alu["start"] == 10_000
    assert alu["end"] == 10_300
    assert alu["length"] == 300  # not 299, not 301


def test_complement_strand_is_translated(rm_file: Path) -> None:
    """RepeatMasker writes 'C' for the minus strand, never '-'."""
    df = parse_repeatmasker_out(rm_file)
    assert str(df[df["repeat_name"] == "AluJb"].iloc[0]["strand"]) == "-"
    assert str(df[df["repeat_name"] == "AluSx1"].iloc[0]["strand"]) == "+"
    assert set(df["strand"].astype(str)) <= {"+", "-"}


def test_class_family_split(rm_file: Path) -> None:
    df = parse_repeatmasker_out(rm_file)
    l1 = df[df["repeat_name"] == "L1HS"].iloc[0]
    assert l1["repeat_class"] == "LINE"
    assert l1["repeat_family"] == "L1"


def test_gzip_and_plain_agree(rm_file: Path, rm_file_gz: Path) -> None:
    a = parse_repeatmasker_out(rm_file)
    b = parse_repeatmasker_out(rm_file_gz)
    pd.testing.assert_frame_equal(a, b)


def test_chrom_filter(rm_file: Path) -> None:
    df = parse_repeatmasker_out(rm_file, chroms=["chr2"])
    assert set(df["chrom"]) == {"chr2"}
    assert len(df) == 1


def test_chrom_map_renames_accessions(tmp_path: Path) -> None:
    """NCBI distributes RefSeq accessions, not chromosome names."""
    p = tmp_path / "acc.out"
    p.write_text(
        RM_HEADER
        + "  463   1.3  0.6  1.7  NC_000001.11  10001 10300 (24) +  AluSx1  SINE/Alu  1 300 (0) 1\n"
    )
    df = parse_repeatmasker_out(p, chrom_map={"NC_000001.11": "chr1"})
    assert df.iloc[0]["chrom"] == "chr1"


def test_excluded_classes_are_counted_not_hidden(rm_file: Path) -> None:
    """Dropping rows silently is how surprises happen; the count is reported."""
    df = parse_repeatmasker_out(rm_file)
    assert df.attrs["n_excluded_by_class"] == 1
    assert df.attrs["n_records_read"] == 5


def test_keeping_all_classes(rm_file: Path) -> None:
    df = parse_repeatmasker_out(rm_file, exclude_classes=())
    assert len(df) == 5
    assert "Simple_repeat" in set(df["repeat_class"])


def test_min_length_filter(rm_file: Path) -> None:
    df = parse_repeatmasker_out(rm_file, min_length=1_000)
    assert set(df["repeat_name"]) == {"L1HS"}


def test_malformed_line_raises_rather_than_guessing(tmp_path: Path) -> None:
    p = tmp_path / "bad.out"
    p.write_text(RM_HEADER + "  463   1.3  0.6  chr1  10001\n")
    with pytest.raises(SchemaError, match="malformed"):
        parse_repeatmasker_out(p)


def test_bad_strand_token_raises(tmp_path: Path) -> None:
    p = tmp_path / "badstrand.out"
    p.write_text(
        RM_HEADER
        + "  463   1.3  0.6  1.7  chr1  10001 10300 (24) ?  AluSx1  SINE/Alu  1 300 (0) 1\n"
    )
    with pytest.raises(SchemaError, match="malformed"):
        parse_repeatmasker_out(p)


def test_te_ids_are_unique_and_traceable(rm_file: Path) -> None:
    df = parse_repeatmasker_out(rm_file)
    assert df["te_id"].is_unique
    alu = df[df["repeat_name"] == "AluSx1"].iloc[0]
    assert alu["te_id"] == "AluSx1|chr1:10000-10300|+"


def test_duplicate_records_get_disambiguated(tmp_path: Path) -> None:
    """Real annotation occasionally repeats a record; uniqueness must survive."""
    line = "  463   1.3  0.6  1.7  chr1  10001 10300 (24) +  AluSx1  SINE/Alu  1 300 (0) 1\n"
    p = tmp_path / "dup.out"
    p.write_text(RM_HEADER + line + line)
    df = parse_repeatmasker_out(p)
    assert len(df) == 2
    assert df["te_id"].is_unique


def test_empty_body_gives_valid_empty_table(tmp_path: Path) -> None:
    p = tmp_path / "empty.out"
    p.write_text(RM_HEADER)
    df = parse_repeatmasker_out(p)
    assert df.empty
    assert list(df.columns) == list(TE_LOCUS_TABLE.column_names)


def test_default_exclusions_cover_simple_repeats() -> None:
    assert "Simple_repeat" in DEFAULT_EXCLUDED_CLASSES
    assert "Low_complexity" in DEFAULT_EXCLUDED_CLASSES


# ------------------------------------------------------------- GTF and models

GTF = """##description: test
chr1\ttest\texon\t1001\t1200\t.\t+\t.\tgene_id "G1"; transcript_id "T1";
chr1\ttest\texon\t2001\t2300\t.\t+\t.\tgene_id "G1"; transcript_id "T1";
chr1\ttest\tCDS\t1051\t1200\t.\t+\t0\tgene_id "G1"; transcript_id "T1";
chr1\ttest\tCDS\t2001\t2100\t.\t+\t0\tgene_id "G1"; transcript_id "T1";
chr1\ttest\texon\t5001\t5500\t.\t-\t.\tgene_id "G2"; transcript_id "T2";
chr1\ttest\tCDS\t5201\t5500\t.\t-\t0\tgene_id "G2"; transcript_id "T2";
"""


@pytest.fixture
def gtf_file(tmp_path: Path) -> Path:
    p = tmp_path / "test.gtf"
    p.write_text(GTF)
    return p


def test_read_gtf_converts_coordinates(gtf_file: Path) -> None:
    g = read_gtf(gtf_file)
    first = g[(g["feature"] == "exon")].sort_values("start").iloc[0]
    assert first["start"] == 1_000  # 1001 -> 1000
    assert first["end"] == 1_200  # inclusive 1200 -> exclusive 1200


def test_read_gtf_filters_features(gtf_file: Path) -> None:
    g = read_gtf(gtf_file, feature_types=("exon",))
    assert set(g["feature"]) == {"exon"}
    assert len(g) == 3


def test_read_gtf_parses_attributes(gtf_file: Path) -> None:
    g = read_gtf(gtf_file)
    assert set(g["gene_id"]) == {"G1", "G2"}
    assert set(g["transcript_id"]) == {"T1", "T2"}


def test_transcript_span_is_outermost_exons(gtf_file: Path) -> None:
    gm = build_gene_models(read_gtf(gtf_file))
    t1 = gm.transcripts.set_index("transcript_id").loc["T1"]
    assert t1["start"] == 1_000
    assert t1["end"] == 2_300


def test_three_utr_derived_on_plus_strand(gtf_file: Path) -> None:
    """Plus strand: exonic sequence at or beyond the CDS end (2100)."""
    gm = build_gene_models(read_gtf(gtf_file))
    utr = gm.three_utr[gm.three_utr["transcript_id"] == "T1"]
    assert len(utr) == 1
    assert int(utr.iloc[0]["start"]) == 2_100
    assert int(utr.iloc[0]["end"]) == 2_300


def test_three_utr_derived_on_minus_strand(gtf_file: Path) -> None:
    """Minus strand: exonic sequence at or before the CDS start (5200)."""
    gm = build_gene_models(read_gtf(gtf_file))
    utr = gm.three_utr[gm.three_utr["transcript_id"] == "T2"]
    assert len(utr) == 1
    assert int(utr.iloc[0]["start"]) == 5_000
    assert int(utr.iloc[0]["end"]) == 5_200


def test_gene_models_without_cds_have_no_utr(tmp_path: Path) -> None:
    p = tmp_path / "noCDS.gtf"
    p.write_text('chr1\tt\texon\t1\t100\t.\t+\t.\tgene_id "G"; transcript_id "T";\n')
    gm = build_gene_models(read_gtf(p))
    assert gm.three_utr.empty
    assert len(gm.transcripts) == 1


# ---------------------------------------------------------- interval indexing


def _brute_overlaps(df: pd.DataFrame, chrom: str, start: int, end: int) -> int:
    sub = df[df["chrom"] == chrom]
    hit = (sub["end"] > start) & (sub["start"] < end)
    return int(hit.sum())


def test_interval_index_finds_nested_intervals() -> None:
    """A long interval starting far upstream must still be found.

    A binary search on starts alone misses this; the running maximum of ends is
    what makes the index correct for nesting.
    """
    df = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 900], "end": [10_000, 950]})
    idx = IntervalIndex(df)
    hits = idx.overlapping("chr1", 5_000, 5_100)
    assert hits.size == 1


def test_interval_index_unknown_contig_is_empty() -> None:
    idx = IntervalIndex(pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [100]}))
    assert idx.overlapping("chrZ", 0, 10).size == 0


def test_overlap_bp_merges_duplicate_cover() -> None:
    """A base covered by two transcripts of one gene counts once, not twice."""
    df = pd.DataFrame({"chrom": ["chr1"] * 2, "start": [100, 150], "end": [200, 250]})
    idx = IntervalIndex(df)
    assert idx.overlap_bp("chr1", 100, 250) == 150  # union 100-250, not 100+100


def test_overlap_bp_is_clipped_to_query() -> None:
    df = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [1_000]})
    idx = IntervalIndex(df)
    assert idx.overlap_bp("chr1", 400, 500) == 100


interval_strategy = st.tuples(
    st.sampled_from(["chr1", "chr2"]),
    st.integers(min_value=0, max_value=5_000),
    st.integers(min_value=1, max_value=2_000),
)


@settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    intervals=st.lists(interval_strategy, min_size=0, max_size=30),
    q_chrom=st.sampled_from(["chr1", "chr2"]),
    q_start=st.integers(min_value=0, max_value=6_000),
    q_len=st.integers(min_value=1, max_value=1_500),
)
def test_interval_index_matches_brute_force(
    intervals: list[tuple[str, int, int]], q_chrom: str, q_start: int, q_len: int
) -> None:
    """Index results must equal a linear scan, for any layout including nesting."""
    df = pd.DataFrame([{"chrom": c, "start": s, "end": s + ln} for c, s, ln in intervals])
    if df.empty:
        df = pd.DataFrame(
            {
                "chrom": pd.Series(dtype="object"),
                "start": pd.Series(dtype="int64"),
                "end": pd.Series(dtype="int64"),
            }
        )
    idx = IntervalIndex(df)
    got = idx.overlapping(q_chrom, q_start, q_start + q_len).size
    assert got == _brute_overlaps(df, q_chrom, q_start, q_start + q_len)


# -------------------------------------------------------- exon overlap flagging


def test_annotate_exon_overlap_quantifies_contamination(gtf_file: Path) -> None:
    """The exon-overlap flag is how TE-only quantifier artefacts stay visible."""
    loci = pd.DataFrame(
        {
            "te_id": ["inside", "half", "outside"],
            "chrom": ["chr1"] * 3,
            "start": [1_050, 1_150, 3_000],
            "end": [1_150, 1_250, 3_100],
            "strand": pd.Categorical(["+"] * 3, categories=["+", "-"]),
            "repeat_name": ["AluSx1"] * 3,
            "repeat_class": ["SINE"] * 3,
            "repeat_family": ["Alu"] * 3,
            "divergence_pct": [5.0] * 3,
            "length": [100, 100, 100],
        }
    )
    gm = build_gene_models(read_gtf(gtf_file))
    out = annotate_exon_overlap(loci, gm.exons).set_index("te_id")

    assert out.loc["inside", "exon_overlap_bp"] == 100
    assert out.loc["inside", "exon_overlap_frac"] == pytest.approx(1.0)
    assert out.loc["half", "exon_overlap_bp"] == 50  # exon ends at 1200
    assert out.loc["half", "exon_overlap_frac"] == pytest.approx(0.5)
    assert out.loc["outside", "exon_overlap_bp"] == 0


def test_annotate_exon_overlap_without_exons() -> None:
    loci = pd.DataFrame(
        {
            "te_id": ["a"],
            "chrom": ["chr1"],
            "start": [0],
            "end": [100],
            "strand": pd.Categorical(["+"], categories=["+", "-"]),
            "repeat_name": ["AluSx1"],
            "repeat_class": ["SINE"],
            "repeat_family": ["Alu"],
            "divergence_pct": [5.0],
            "length": [100],
        }
    )
    out = annotate_exon_overlap(loci, pd.DataFrame())
    assert out.iloc[0]["exon_overlap_bp"] == 0
    assert np.isfinite(out.iloc[0]["exon_overlap_frac"])
