"""Tests for the command line interface.

Driven in-process via ``main([...])`` rather than by subprocess, so that failures
surface as real tracebacks and the argument wiring is covered. The subprocess
path is exercised separately by ``scripts/smoke_test.sh`` in CI, which checks the
things an in-process test cannot: the installed entry point, and the file formats
actually written between stages.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from dormite.cli import _json_safe, build_parser, main

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def annotated(tmp_path: Path) -> dict[str, Path]:
    """Run `annotate` once and hand back the paths it produced."""
    out = tmp_path / "te_loci.tsv.gz"
    rc = main(
        [
            "annotate",
            "--rm-out",
            str(FIXTURES / "toy.rm.out"),
            "--gtf",
            str(FIXTURES / "toy.gtf"),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    return {
        "te_loci": out,
        "transcripts": tmp_path / "transcripts.tsv.gz",
        "exons": tmp_path / "exons.tsv.gz",
        "three_utr": tmp_path / "three_utr.tsv.gz",
        "dir": tmp_path,
    }


# ------------------------------------------------------------------ parser


def test_version_flag_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--version"])
    assert exc.value.code == 0


def test_subcommand_is_required() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_json_safe_drops_the_argparse_callback() -> None:
    """Regression: vars(Namespace) carries `func`, which is not serialisable."""
    safe = _json_safe({"func": lambda: None, "alpha": 0.05, "path": Path("/tmp/x")})
    assert "func" not in safe
    assert safe["alpha"] == 0.05
    assert isinstance(safe["path"], str)
    json.dumps(safe)  # must not raise


# ---------------------------------------------------------------- annotate


def test_annotate_writes_locus_and_model_tables(annotated: dict[str, Path]) -> None:
    for key in ("te_loci", "transcripts", "exons", "three_utr"):
        assert annotated[key].exists(), f"{key} not written"
    te = pd.read_csv(annotated["te_loci"], sep="\t")
    assert len(te) == 50  # 51 records, 1 simple repeat excluded
    assert "exon_overlap_frac" in te.columns


def test_annotate_writes_provenance_with_checksums(annotated: dict[str, Path]) -> None:
    rec = json.loads((annotated["dir"] / "provenance_annotate.json").read_text())
    assert rec["stage"] == "annotate"
    assert len(rec["inputs"]) == 2
    assert all(len(i["sha256"]) == 64 for i in rec["inputs"])
    assert "func" not in rec["parameters"]


def test_annotate_respects_chrom_filter(tmp_path: Path) -> None:
    out = tmp_path / "te.tsv.gz"
    assert (
        main(
            [
                "annotate",
                "--rm-out",
                str(FIXTURES / "toy.rm.out"),
                "--chroms",
                "chrNOPE",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert len(pd.read_csv(out, sep="\t")) == 0


def test_annotate_with_chrom_map(tmp_path: Path) -> None:
    rm = tmp_path / "acc.out"
    rm.write_text(
        "   SW   perc perc perc  query\nscore   div.\n\n"
        "  463   1.3  0.6  1.7  NC_000001.11  10001 10300 (24) +  AluSx1  SINE/Alu  1 300 (0) 1\n"
    )
    cmap = tmp_path / "map.json"
    cmap.write_text(json.dumps({"NC_000001.11": "chr1"}))
    out = tmp_path / "te.tsv.gz"
    assert main(["annotate", "--rm-out", str(rm), "--chrom-map", str(cmap), "--out", str(out)]) == 0
    assert pd.read_csv(out, sep="\t")["chrom"].iloc[0] == "chr1"


def test_annotate_missing_file_returns_error_code(tmp_path: Path) -> None:
    assert (
        main(
            [
                "annotate",
                "--rm-out",
                str(tmp_path / "nope.out"),
                "--out",
                str(tmp_path / "o.tsv.gz"),
            ]
        )
        == 2
    )


# ----------------------------------------------------------------- irpairs


def test_irpairs_with_transcript_context(annotated: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "pairs.tsv.gz"
    rc = main(
        [
            "irpairs",
            "--te-loci",
            str(annotated["te_loci"]),
            "--family",
            "Alu",
            "--transcripts",
            str(annotated["transcripts"]),
            "--exons",
            str(annotated["exons"]),
            "--three-utr",
            str(annotated["three_utr"]),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    pairs = pd.read_csv(out, sep="\t")
    assert len(pairs) > 0
    assert set(pairs["transcript_context"]) <= {
        "shared_3utr",
        "shared_intron",
        "shared_transcript",
        "intergenic",
    }
    # With gene models supplied, at least some pairs must land inside a transcript.
    assert (pairs["transcript_context"] != "intergenic").any()


def test_irpairs_without_models_is_all_intergenic(
    annotated: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "pairs2.tsv.gz"
    assert (
        main(
            [
                "irpairs",
                "--te-loci",
                str(annotated["te_loci"]),
                "--family",
                "Alu",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    pairs = pd.read_csv(out, sep="\t")
    assert set(pairs["transcript_context"]) == {"intergenic"}


def test_irpairs_partner_cap_disabled_by_zero(annotated: dict[str, Path], tmp_path: Path) -> None:
    capped = tmp_path / "capped.tsv.gz"
    uncapped = tmp_path / "uncapped.tsv.gz"
    main(
        [
            "irpairs",
            "--te-loci",
            str(annotated["te_loci"]),
            "--family",
            "Alu",
            "--max-partners",
            "1",
            "--out",
            str(capped),
        ]
    )
    main(
        [
            "irpairs",
            "--te-loci",
            str(annotated["te_loci"]),
            "--family",
            "Alu",
            "--max-partners",
            "0",
            "--out",
            str(uncapped),
        ]
    )
    assert len(pd.read_csv(capped, sep="\t")) < len(pd.read_csv(uncapped, sep="\t"))


# ------------------------------------------------------------------- quant


def test_quant_reads_and_filters(tmp_path: Path) -> None:
    out = tmp_path / "counts.tsv.gz"
    rc = main(
        [
            "quant",
            "--input",
            str(FIXTURES / "toy_counts.tsv"),
            "--format",
            "tetranscripts",
            "--min-count",
            "10",
            "--min-samples",
            "2",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    counts = pd.read_csv(out, sep="\t")
    assert set(counts.columns) == {"feature_id", "feature_type", "sample_id", "count"}
    assert "gene" in set(counts["feature_type"])


def test_quant_rejects_unknown_format(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "quant",
                "--input",
                str(FIXTURES / "toy_counts.tsv"),
                "--format",
                "nonsense",
                "--out",
                str(tmp_path / "x.tsv.gz"),
            ]
        )


# ------------------------------------------------------------------- score


@pytest.fixture
def counts_file(tmp_path: Path) -> Path:
    out = tmp_path / "counts.tsv.gz"
    main(
        [
            "quant",
            "--input",
            str(FIXTURES / "toy_counts.tsv"),
            "--format",
            "tetranscripts",
            "--out",
            str(out),
        ]
    )
    return out


def test_score_with_builtin_markers(counts_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "scores.tsv"
    assert main(["score", "--counts", str(counts_file), "--out", str(out)]) == 0
    scores = pd.read_csv(out, sep="\t")
    assert "dormancy_score" in set(scores["score_name"])
    # The fixture is built with arrest up and proliferation down in treated.
    treated = scores[
        (scores["score_name"] == "dormancy_score") & scores["sample_id"].str.startswith("treat")
    ]["value"]
    control = scores[
        (scores["score_name"] == "dormancy_score") & scores["sample_id"].str.startswith("ctrl")
    ]["value"]
    assert treated.mean() > control.mean()


def test_score_with_supplied_signature_json(counts_file: Path, tmp_path: Path) -> None:
    sig = tmp_path / "sig.json"
    sig.write_text(json.dumps({"up": ["CDKN1A", "CDKN1B"], "down": ["MKI67", "TOP2A"]}))
    out = tmp_path / "scores.tsv"
    assert (
        main(["score", "--counts", str(counts_file), "--signatures", str(sig), "--out", str(out)])
        == 0
    )
    assert "dormancy_score" in set(pd.read_csv(out, sep="\t")["score_name"])


def test_score_with_supplied_signature_tsv(counts_file: Path, tmp_path: Path) -> None:
    sig = tmp_path / "sig.tsv"
    sig.write_text("gene\tdirection\nCDKN1A\tup\nMKI67\tdown\n")
    out = tmp_path / "scores.tsv"
    assert (
        main(["score", "--counts", str(counts_file), "--signatures", str(sig), "--out", str(out)])
        == 0
    )


def test_score_rejects_malformed_signature(counts_file: Path, tmp_path: Path) -> None:
    sig = tmp_path / "bad.tsv"
    sig.write_text("something\telse\nA\tB\n")
    assert (
        main(
            [
                "score",
                "--counts",
                str(counts_file),
                "--signatures",
                str(sig),
                "--out",
                str(tmp_path / "s.tsv"),
            ]
        )
        == 2
    )


def test_score_writes_permutation_null(counts_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "scores.tsv"
    assert (
        main(
            [
                "score",
                "--counts",
                str(counts_file),
                "--permutations",
                "20",
                "--seed",
                "1",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    null = pd.read_csv(tmp_path / "permutation_null.tsv.gz", sep="\t")
    assert int(null["n_permutations"].iloc[0]) == 20
    assert (null["p_empirical"] > 0).all()


def test_score_survives_unmatched_ir_pairs(
    counts_file: Path, annotated: dict[str, Path], tmp_path: Path
) -> None:
    """A locus-identifier mismatch must be reported, not crash the stage."""
    pairs = tmp_path / "pairs.tsv.gz"
    main(
        ["irpairs", "--te-loci", str(annotated["te_loci"]), "--family", "Alu", "--out", str(pairs)]
    )
    out = tmp_path / "scores.tsv"
    assert (
        main(["score", "--counts", str(counts_file), "--ir-pairs", str(pairs), "--out", str(out)])
        == 0
    )
    # dormancy still produced even though ir_dsrna_load could not be computed.
    assert "dormancy_score" in set(pd.read_csv(out, sep="\t")["score_name"])


# ---------------------------------------------------------------------- de


def test_de_runs_and_exports(counts_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "de.tsv.gz"
    export = tmp_path / "deseq2"
    rc = main(
        [
            "de",
            "--counts",
            str(counts_file),
            "--samples",
            str(FIXTURES / "toy_samples.tsv"),
            "--reference",
            "ctrl",
            "--test",
            "treat",
            "--export-deseq2",
            str(export),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    table = pd.read_csv(out, sep="\t")
    assert {"log2_fold_change", "padj", "feature_type"} <= set(table.columns)
    assert (export / "counts_matrix.tsv").exists()
    assert (export / "coldata.tsv").exists()
    assert (tmp_path / "size_factors.tsv").exists()


def test_de_bad_level_returns_error_code(counts_file: Path, tmp_path: Path) -> None:
    assert (
        main(
            [
                "de",
                "--counts",
                str(counts_file),
                "--samples",
                str(FIXTURES / "toy_samples.tsv"),
                "--reference",
                "ctrl",
                "--test",
                "nope",
                "--out",
                str(tmp_path / "de.tsv.gz"),
            ]
        )
        == 2
    )


# ---------------------------------------------------------------- survival


def test_survival_runs_end_to_end(counts_file: Path, tmp_path: Path) -> None:
    scores = tmp_path / "scores.tsv"
    main(["score", "--counts", str(counts_file), "--out", str(scores)])
    out = tmp_path / "cox.tsv"
    rc = main(
        [
            "survival",
            "--scores",
            str(scores),
            "--clinical",
            str(FIXTURES / "toy_clinical.tsv"),
            "--covariates",
            "dormancy_score",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    cox = pd.read_csv(out, sep="\t")
    assert {"coef", "hazard_ratio", "se", "p"} <= set(cox.columns)
    assert (tmp_path / "ph_test.tsv").exists()
    assert (tmp_path / "km_curves.tsv.gz").exists()


def test_survival_unknown_covariate_exits(counts_file: Path, tmp_path: Path) -> None:
    scores = tmp_path / "scores.tsv"
    main(["score", "--counts", str(counts_file), "--out", str(scores)])
    with pytest.raises(SystemExit):
        main(
            [
                "survival",
                "--scores",
                str(scores),
                "--clinical",
                str(FIXTURES / "toy_clinical.tsv"),
                "--covariates",
                "not_a_score",
                "--out",
                str(tmp_path / "c.tsv"),
            ]
        )


def test_survival_breslow_option(counts_file: Path, tmp_path: Path) -> None:
    scores = tmp_path / "scores.tsv"
    main(["score", "--counts", str(counts_file), "--out", str(scores)])
    out = tmp_path / "cox_breslow.tsv"
    assert (
        main(
            [
                "survival",
                "--scores",
                str(scores),
                "--clinical",
                str(FIXTURES / "toy_clinical.tsv"),
                "--covariates",
                "dormancy_score",
                "--ties",
                "breslow",
                "--out",
                str(out),
            ]
        )
        == 0
    )


# ------------------------------------------------- exon-overlap partitioning


def test_quant_flag_exonic_writes_partitions(annotated: dict[str, Path], tmp_path: Path) -> None:
    """The flag the README names as the project's distinguishing contribution.

    Regression: three documents described `--flag-exonic` while the CLI had no
    such option, so anyone who tried the documented command got an argparse
    error. This test exists so that cannot recur.
    """
    out = tmp_path / "counts.tsv.gz"
    rc = main(
        [
            "quant",
            "--input",
            str(FIXTURES / "toy_counts.tsv"),
            "--format",
            "tetranscripts",
            "--te-loci",
            str(annotated["te_loci"]),
            "--flag-exonic",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    for part in ("clean", "exonic", "unannotated"):
        assert (tmp_path / f"counts.{part}.tsv.gz").exists(), f"{part} partition missing"

    clean = pd.read_csv(tmp_path / "counts.clean.tsv.gz", sep="\t")
    exonic = pd.read_csv(tmp_path / "counts.exonic.tsv.gz", sep="\t")
    # The toy annotation puts some loci inside the gene and some outside.
    assert len(clean) > 0 and len(exonic) > 0
    assert set(clean["feature_id"]).isdisjoint(set(exonic["feature_id"]))
    assert set(clean["feature_type"].astype(str)) == {"te_locus"}


def test_quant_flag_exonic_threshold_moves_loci(annotated: dict[str, Path], tmp_path: Path) -> None:
    """A threshold of 1.0 means only wholly exonic loci count as exonic."""

    def n_exonic(frac: str, tag: str) -> int:
        out = tmp_path / f"c{tag}.tsv.gz"
        main(
            [
                "quant",
                "--input",
                str(FIXTURES / "toy_counts.tsv"),
                "--format",
                "tetranscripts",
                "--te-loci",
                str(annotated["te_loci"]),
                "--flag-exonic",
                "--max-exon-frac",
                frac,
                "--out",
                str(out),
            ]
        )
        return len(pd.read_csv(tmp_path / f"c{tag}.exonic.tsv.gz", sep="\t"))

    assert n_exonic("0.0", "a") >= n_exonic("0.99", "b")


def test_quant_flag_exonic_requires_te_loci(tmp_path: Path) -> None:
    assert (
        main(
            [
                "quant",
                "--input",
                str(FIXTURES / "toy_counts.tsv"),
                "--format",
                "tetranscripts",
                "--flag-exonic",
                "--out",
                str(tmp_path / "c.tsv.gz"),
            ]
        )
        == 2
    )


def test_quant_flag_exonic_requires_exon_annotation(tmp_path: Path) -> None:
    """A TE table built without --gtf has no exon_overlap_frac; say so clearly."""
    bare = tmp_path / "bare.tsv.gz"
    main(["annotate", "--rm-out", str(FIXTURES / "toy.rm.out"), "--out", str(bare)])
    assert (
        main(
            [
                "quant",
                "--input",
                str(FIXTURES / "toy_counts.tsv"),
                "--format",
                "tetranscripts",
                "--te-loci",
                str(bare),
                "--flag-exonic",
                "--out",
                str(tmp_path / "c.tsv.gz"),
            ]
        )
        == 2
    )


def test_irpairs_exon_table_is_not_the_locus_table(
    annotated: dict[str, Path], tmp_path: Path
) -> None:
    """Passing the TE locus table as --exons makes shared_intron unreachable.

    Regression: the Snakefile and the README quick start both did exactly this.
    Every element trivially "touches" the locus table, so intronic pairs were
    silently relabelled shared_transcript. The smoke test happened to be correct,
    which is why nothing caught it.
    """
    correct = tmp_path / "correct.tsv.gz"
    wrong = tmp_path / "wrong.tsv.gz"
    common = [
        "irpairs",
        "--te-loci",
        str(annotated["te_loci"]),
        "--family",
        "Alu",
        "--transcripts",
        str(annotated["transcripts"]),
        "--three-utr",
        str(annotated["three_utr"]),
    ]
    main([*common, "--exons", str(annotated["exons"]), "--out", str(correct)])
    main([*common, "--exons", str(annotated["te_loci"]), "--out", str(wrong)])

    ctx_ok = set(pd.read_csv(correct, sep="\t")["transcript_context"])
    ctx_bad = set(pd.read_csv(wrong, sep="\t")["transcript_context"])
    assert "shared_intron" in ctx_ok
    assert "shared_intron" not in ctx_bad
