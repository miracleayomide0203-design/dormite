"""Tests for quantifier readers and count transforms."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dormite.quant import (
    NON_FEATURE_ROWS,
    classify_feature_ids,
    cpm,
    filter_low_count,
    load_counts,
    partition_by_exon_overlap,
    read_count_matrix,
    read_squire,
    read_telescope_report,
    to_wide,
)
from dormite.schemas import COUNT_TABLE, SchemaError

# Mirrors the real GSE231776 Telescope matrix: a 'TE' id column, sample columns,
# and an HTSeq bookkeeping row mixed in among the loci.
TELESCOPE_MATRIX = """TE\tEP\thTERT_1\tSV40_1
L1FLnI_10p11.22u\t44054\t37907\t35570
__no_feature\t38920\t40905\t28306
L1FLnI_Xq23d\t5256\t3192\t3468
L1FLnI_6p22.3e\t2907\t2551\t2117
"""

# Mirrors the real TEtranscripts table: genes and TE subfamilies in one file.
TETRANSCRIPTS_MATRIX = """gene/TE\tEP\thTERT_1\tSV40_1
ENSG00000000003.12\t866\t668\t696
ENSG00000000005.5\t0\t0\t0
AluSx1:Alu:SINE\t1200\t1500\t2400
L1HS:L1:LINE\t300\t450\t900
"""


@pytest.fixture
def telescope_matrix(tmp_path: Path) -> Path:
    p = tmp_path / "telescope.txt"
    p.write_text(TELESCOPE_MATRIX)
    return p


@pytest.fixture
def tetranscripts_matrix(tmp_path: Path) -> Path:
    p = tmp_path / "tetranscripts.txt"
    p.write_text(TETRANSCRIPTS_MATRIX)
    return p


# ----------------------------------------------------------- classification


def test_classify_subfamily_gene_and_locus() -> None:
    got = classify_feature_ids(
        ["AluSx1:Alu:SINE", "ENSG00000000003.12", "L1FLnI_10p11.22u", "LOC100996442"]
    )
    assert list(got) == ["te_subfamily", "gene", "te_locus", "gene"]


def test_classify_handles_pipe_style_locus_ids() -> None:
    """dormiTE's own locus ids must not be mistaken for subfamilies."""
    assert list(classify_feature_ids(["AluSx1|chr1:10000-10300|+"])) == ["te_locus"]


# -------------------------------------------------------------- matrix read


def test_telescope_matrix_reads_to_long_form(telescope_matrix: Path) -> None:
    counts = load_counts(telescope_matrix, "telescope_matrix")
    COUNT_TABLE.validate(counts)
    assert set(counts["sample_id"]) == {"EP", "hTERT_1", "SV40_1"}
    assert set(counts["feature_type"].astype(str)) == {"te_locus"}
    # 3 real loci x 3 samples; the bookkeeping row is removed.
    assert len(counts) == 9


def test_bookkeeping_rows_are_reported_not_silently_dropped(
    telescope_matrix: Path,
) -> None:
    """The unassigned fraction is a real quality signal for repeat data."""
    counts = load_counts(telescope_matrix, "telescope_matrix")
    totals = counts.attrs["non_feature_totals"]
    assert "__no_feature" in totals
    assert totals["__no_feature"] == 38920 + 40905 + 28306


def test_values_survive_the_round_trip(telescope_matrix: Path) -> None:
    counts = load_counts(telescope_matrix, "telescope_matrix")
    wide = to_wide(counts)
    assert wide.loc["L1FLnI_10p11.22u", "EP"] == 44054
    assert wide.loc["L1FLnI_Xq23d", "SV40_1"] == 3468


def test_tetranscripts_separates_genes_from_te_subfamilies(
    tetranscripts_matrix: Path,
) -> None:
    counts = load_counts(tetranscripts_matrix, "tetranscripts")
    kinds = counts.groupby("feature_type", observed=True)["feature_id"].nunique()
    assert kinds["gene"] == 2
    assert kinds["te_subfamily"] == 2


def test_gzip_matrix_is_transparent(tmp_path: Path) -> None:
    p = tmp_path / "t.txt.gz"
    with gzip.open(p, "wt") as fh:
        fh.write(TELESCOPE_MATRIX)
    counts = load_counts(p, "telescope_matrix")
    assert len(counts) == 9


def test_duplicate_feature_ids_raise(tmp_path: Path) -> None:
    p = tmp_path / "dup.txt"
    p.write_text("TE\tS1\nL1a\t5\nL1a\t7\n")
    with pytest.raises(SchemaError, match="duplicate feature"):
        load_counts(p, "telescope_matrix")


def test_negative_counts_raise(tmp_path: Path) -> None:
    p = tmp_path / "neg.txt"
    p.write_text("TE\tS1\nL1a\t-5\n")
    with pytest.raises(SchemaError, match="negative counts"):
        load_counts(p, "telescope_matrix")


def test_non_numeric_sample_column_raises(tmp_path: Path) -> None:
    """Catches the common error of the identifier column not being first."""
    p = tmp_path / "bad.txt"
    p.write_text("TE\tname\tS1\nL1a\tfoo\t5\n")
    with pytest.raises(SchemaError, match="non-numeric sample column"):
        load_counts(p, "telescope_matrix")


def test_single_column_file_raises(tmp_path: Path) -> None:
    p = tmp_path / "one.txt"
    p.write_text("TE\nL1a\n")
    with pytest.raises(SchemaError, match="at least one sample column"):
        load_counts(p, "telescope_matrix")


def test_fractional_counts_are_rounded_and_flagged(tmp_path: Path) -> None:
    """Telescope and RSEM emit estimated counts; rounding must be announced."""
    p = tmp_path / "frac.txt"
    p.write_text("TE\tS1\nL1a\t5.4\nL1b\t2.6\n")
    counts = load_counts(p, "telescope_matrix")
    assert counts.attrs["counts_were_rounded"] is True
    assert sorted(counts["count"]) == [3, 5]


def test_integer_counts_are_not_flagged_as_rounded(telescope_matrix: Path) -> None:
    counts = load_counts(telescope_matrix, "telescope_matrix")
    assert counts.attrs["counts_were_rounded"] is False


def test_unknown_format_raises(telescope_matrix: Path) -> None:
    with pytest.raises(ValueError, match="unknown quantifier format"):
        load_counts(telescope_matrix, "not_a_format")  # type: ignore[arg-type]


# ------------------------------------------------------- telescope report


def test_telescope_report_uses_final_count(tmp_path: Path) -> None:
    """unique_count discards the multi-mappers Telescope exists to resolve."""
    p = tmp_path / "S1-telescope_report.tsv"
    p.write_text(
        "## RunInfo\n"
        "transcript\ttranscript_length\tfinal_count\tunique_count\n"
        "L1a\t6000\t120\t10\n"
        "L1b\t300\t45\t45\n"
        "__no_feature\t0\t999\t999\n"
    )
    counts = read_telescope_report(p)
    assert set(counts["feature_id"]) == {"L1a", "L1b"}
    assert int(counts.loc[counts["feature_id"] == "L1a", "count"].iloc[0]) == 120
    assert counts["sample_id"].iloc[0] == "S1-telescope_report"


def test_telescope_report_without_final_count_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.tsv"
    p.write_text("transcript\tunique_count\nL1a\t10\n")
    with pytest.raises(SchemaError, match="final_count"):
        read_telescope_report(p)


def test_telescope_report_requires_transcript_column(tmp_path: Path) -> None:
    p = tmp_path / "bad2.tsv"
    p.write_text("locus\tfinal_count\nL1a\t10\n")
    with pytest.raises(SchemaError, match="transcript"):
        read_telescope_report(p)


# -------------------------------------------------------------------- squire


def test_squire_builds_coordinate_keyed_ids(tmp_path: Path) -> None:
    p = tmp_path / "x_TEcounts.txt"
    p.write_text(
        "Sample\tTE_chr\tTE_start\tTE_stop\tTE_name\ttot_counts\nS1\tchr1\t1000\t1300\tAluSx1\t42\n"
    )
    counts = read_squire(p)
    assert counts["feature_id"].iloc[0] == "AluSx1|chr1:1000-1300"
    assert counts["sample_id"].iloc[0] == "S1"


def test_squire_missing_columns_raise(tmp_path: Path) -> None:
    p = tmp_path / "bad_TEcounts.txt"
    p.write_text("TE_chr\tTE_start\nchr1\t1\n")
    with pytest.raises(SchemaError, match="missing column"):
        read_squire(p)


# ----------------------------------------------------------------- transforms


def _long(d: dict[str, dict[str, int]], ftype: str = "te_locus") -> pd.DataFrame:
    rows = [
        {"feature_id": f, "feature_type": ftype, "sample_id": s, "count": c}
        for f, per in d.items()
        for s, c in per.items()
    ]
    df = pd.DataFrame(rows)
    df["feature_type"] = pd.Categorical(
        df["feature_type"], categories=["te_locus", "te_subfamily", "gene"]
    )
    df["count"] = df["count"].astype("int64")
    return df


def test_to_wide_fills_missing_with_zero() -> None:
    counts = _long({"a": {"S1": 5}, "b": {"S2": 7}})
    wide = to_wide(counts)
    assert wide.loc["a", "S2"] == 0
    assert wide.loc["b", "S1"] == 0


def test_filter_low_count_applies_both_thresholds() -> None:
    counts = _long(
        {
            "keep": {"S1": 20, "S2": 30, "S3": 40},
            "one_sample": {"S1": 100, "S2": 0, "S3": 1},
            "drop": {"S1": 1, "S2": 2, "S3": 0},
        }
    )
    kept = filter_low_count(counts, min_count=10, min_samples=2)
    assert set(kept["feature_id"]) == {"keep"}
    assert kept.attrs["n_features_before_filter"] == 3
    assert kept.attrs["n_features_after_filter"] == 1


def test_cpm_sums_to_one_million_per_sample() -> None:
    counts = _long({"a": {"S1": 1}, "b": {"S1": 3}})
    out = cpm(counts)
    assert out["cpm"].sum() == pytest.approx(1e6)
    assert out.attrs["library_sizes"]["S1"] == 4


def test_log_cpm_uses_prior() -> None:
    counts = _long({"a": {"S1": 0}, "b": {"S1": 4}})
    out = cpm(counts, log=True, prior=1.0)
    zero_row = out[out["feature_id"] == "a"]["cpm"].iloc[0]
    assert zero_row == pytest.approx(0.0)  # log2(0 + 1)


def test_cpm_rejects_empty_library() -> None:
    counts = _long({"a": {"S1": 0}})
    with pytest.raises(SchemaError, match="zero total counts"):
        cpm(counts)


# -------------------------------------------------- exon-overlap partitioning


def _loci_with_frac(fracs: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"te_id": list(fracs), "exon_overlap_frac": list(fracs.values())})


def test_partition_separates_exonic_loci() -> None:
    counts = _long({"clean": {"S1": 10}, "exonic": {"S1": 90}, "novel": {"S1": 5}})
    loci = _loci_with_frac({"clean": 0.0, "exonic": 0.8})
    parts = partition_by_exon_overlap(counts, loci)

    assert set(parts["clean"]["feature_id"]) == {"clean"}
    assert set(parts["exonic"]["feature_id"]) == {"exonic"}
    assert set(parts["unannotated"]["feature_id"]) == {"novel"}


def test_partition_threshold_is_configurable() -> None:
    counts = _long({"a": {"S1": 10}})
    loci = _loci_with_frac({"a": 0.25})
    assert len(partition_by_exon_overlap(counts, loci, max_exon_frac=0.5)["clean"]) == 1
    assert len(partition_by_exon_overlap(counts, loci, max_exon_frac=0.1)["exonic"]) == 1


def test_partition_requires_annotation() -> None:
    counts = _long({"a": {"S1": 10}})
    with pytest.raises(ValueError, match="exon_overlap_frac"):
        partition_by_exon_overlap(counts, pd.DataFrame({"te_id": ["a"]}))


def test_non_feature_row_names_cover_htseq_vocabulary() -> None:
    assert "__no_feature" in NON_FEATURE_ROWS
    assert "__alignment_not_unique" in NON_FEATURE_ROWS
    assert np.all([r.strip() == r for r in NON_FEATURE_ROWS])


def test_classify_recognises_hgnc_symbols() -> None:
    """Bare gene symbols must not be mistaken for TE loci.

    They were, until the smoke test caught it: a count matrix keyed by HGNC
    symbol produced zero 'gene' features, and every signature score then failed
    with 'none of the requested features are in the count table'.
    """
    got = classify_feature_ids(["CDKN1A", "MKI67", "HLA-A", "ADAR", "IFIH1"])
    assert list(got) == ["gene"] * 5


def test_classify_still_calls_quantifier_locus_ids_te_locus() -> None:
    got = classify_feature_ids(
        ["L1FLnI_10p11.22u", "AluSx1|chr1:10000-10300|+", "AluSx1|chr1:1000-1300"]
    )
    assert list(got) == ["te_locus"] * 3


def test_classify_prefers_subfamily_form_over_symbol_form() -> None:
    """A three-field name is a subfamily even when its first field looks uppercase."""
    assert list(classify_feature_ids(["L1HS:L1:LINE"])) == ["te_subfamily"]


def test_feature_type_override_beats_the_heuristic(tmp_path: Path) -> None:
    """The documented escape hatch for files that break the naming convention."""
    p = tmp_path / "upper.txt"
    p.write_text("TE\tS1\nL1HS\t10\nMIR\t20\n")
    # Heuristic alone would call these genes.
    assert list(classify_feature_ids(["L1HS", "MIR"])) == ["gene", "gene"]
    # The override settles it.
    counts = read_count_matrix(p, feature_type="te_subfamily")
    assert set(counts["feature_type"].astype(str)) == {"te_subfamily"}
