"""Command line interface.

Each subcommand is one stage of the pipeline and writes a table plus a
``provenance.json`` recording the package version, the parameters, and the
SHA-256 of every input. Without that record a result on disk cannot be traced
back to the inputs that made it, and six months later nobody can tell whether a
figure came from the annotation they think it did.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__
from .annotation import (
    annotate_exon_overlap,
    build_gene_models,
    parse_repeatmasker_out,
    read_gtf,
)
from .de import differential_expression, export_for_deseq2
from .irpairs import IrPairParams, find_ir_pairs
from .quant import (
    QUANT_FORMATS,
    filter_low_count,
    load_counts,
    partition_by_exon_overlap,
)
from .scoring import (
    adar_buffer_score,
    combine_scores,
    dormancy_score,
    ir_dsrna_load,
    permutation_pvalue,
)
from .survival import cox_ph, kaplan_meier, logrank_test, schoenfeld_test

__all__ = ["main", "build_parser"]


def _sha256(path: Path, *, limit: int = 1 << 30) -> str:
    h = hashlib.sha256()
    read = 0
    with path.open("rb") as fh:
        while read < limit:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            read += len(chunk)
    return h.hexdigest()


def _json_safe(params: dict[str, Any]) -> dict[str, Any]:
    """Keep only values that round-trip through JSON.

    ``vars(argparse.Namespace)`` carries the subcommand callback installed by
    ``set_defaults(func=...)``, which is not serialisable. Dropping or stringifying
    unserialisable values beats letting the whole provenance record fail: a record
    missing one key is still useful, and a crash at the end of a long stage is not.
    """
    safe: dict[str, Any] = {}
    for key, value in params.items():
        if key == "func":
            continue
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            safe[key] = repr(value)
        else:
            safe[key] = value
    return safe


def _write_provenance(
    out_dir: Path, stage: str, params: dict[str, Any], inputs: list[Path]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "stage": stage,
        "dormite_version": __version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parameters": _json_safe(params),
        "inputs": [
            {
                "path": str(p),
                "bytes": p.stat().st_size if p.exists() else None,
                "sha256": _sha256(p) if p.exists() else None,
            }
            for p in inputs
        ],
    }
    (out_dir / f"provenance_{stage}.json").write_text(json.dumps(record, indent=2))


def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        try:
            df.to_parquet(path)
            return
        except Exception:  # pragma: no cover - depends on optional pyarrow
            path = path.with_suffix(".tsv.gz")
            print(f"  (parquet unavailable; writing {path.name})", file=sys.stderr)
    df.to_csv(path, sep="\t", index=False)


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t")


def _read_signature(path: Path) -> dict[str, list[str]]:
    """Read a signature file: JSON with ``up``/``down``, or a two-column TSV."""
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        return {k: [str(x) for x in v] for k, v in data.items()}
    df = pd.read_csv(path, sep="\t")
    if "direction" in df.columns and "gene" in df.columns:
        return {
            d: df.loc[df["direction"] == d, "gene"].astype(str).tolist()
            for d in df["direction"].unique()
        }
    raise ValueError(
        f"{path}: expected JSON with 'up'/'down' keys, or a TSV with 'gene' and "
        f"'direction' columns; got columns {list(df.columns)}"
    )


# --------------------------------------------------------------- subcommands


def cmd_annotate(args: argparse.Namespace) -> int:
    chrom_map = json.loads(Path(args.chrom_map).read_text()) if args.chrom_map else None
    te = parse_repeatmasker_out(
        args.rm_out,
        chroms=args.chroms,
        min_length=args.min_length,
        chrom_map=chrom_map,
    )
    print(
        f"parsed {len(te):,} TE loci from {te.attrs['n_records_read']:,} records "
        f"({te.attrs['n_excluded_by_class']:,} excluded by class, "
        f"{te.attrs['n_excluded_short']:,} below {args.min_length} bp)"
    )

    if args.gtf:
        gtf = read_gtf(args.gtf, chroms=args.chroms, chrom_map=chrom_map)
        models = build_gene_models(gtf)
        te = annotate_exon_overlap(te, models.exons)
        exonic = int((te["exon_overlap_frac"] > 0).sum())
        print(
            f"annotated exon overlap: {exonic:,} loci ({100 * exonic / max(len(te), 1):.1f}%) "
            f"touch an exon"
        )
        out_dir = Path(args.out).parent
        _save(models.transcripts, out_dir / "transcripts.tsv.gz")
        _save(models.three_utr, out_dir / "three_utr.tsv.gz")
        # The exon table is what `irpairs` needs to tell an intronic pair from an
        # exonic one, so it is written here rather than re-parsed from the GTF.
        _save(models.exons, out_dir / "exons.tsv.gz")

    _save(te, Path(args.out))
    _write_provenance(
        Path(args.out).parent,
        "annotate",
        {"chroms": args.chroms, "min_length": args.min_length, "gtf": args.gtf},
        [Path(p) for p in [args.rm_out, args.gtf] if p],
    )
    print(f"wrote {args.out}")
    return 0


def cmd_irpairs(args: argparse.Namespace) -> int:
    te = _read_table(Path(args.te_loci))
    if args.family:
        te = te[te["repeat_family"].isin(args.family)]
        print(f"restricted to families {args.family}: {len(te):,} loci")

    params = IrPairParams(
        max_gap=args.max_gap,
        min_arm_len=args.min_arm_len,
        allow_mixed_family=args.allow_mixed_family,
        max_partners=None if args.max_partners <= 0 else args.max_partners,
    )

    models = None
    if args.transcripts and args.exons:
        from .annotation import GeneModels

        models = GeneModels(
            transcripts=_read_table(Path(args.transcripts)),
            exons=_read_table(Path(args.exons)),
            three_utr=_read_table(Path(args.three_utr)) if args.three_utr else pd.DataFrame(),
        )

    pairs = find_ir_pairs(te, params, models)
    print(f"found {len(pairs):,} inverted-repeat pairs")
    if len(pairs):
        print(pairs["transcript_context"].value_counts().to_string())
        print(
            f"median gap {pairs['gap_bp'].median():.0f} bp, "
            f"median duplex score {pairs['duplex_score'].median():.3f}"
        )

    _save(pairs, Path(args.out))
    _write_provenance(Path(args.out).parent, "irpairs", vars(args), [Path(args.te_loci)])
    print(f"wrote {args.out}")
    return 0


def cmd_quant(args: argparse.Namespace) -> int:
    frames = [load_counts(p, args.format) for p in args.input]
    counts = pd.concat(frames, ignore_index=True)
    print(
        f"loaded {counts['feature_id'].nunique():,} features x "
        f"{counts['sample_id'].nunique()} samples ({args.format})"
    )
    for f in frames:
        if f.attrs.get("non_feature_totals"):
            print("  unassigned rows:", f.attrs["non_feature_totals"])
        if f.attrs.get("counts_were_rounded"):
            print("  note: fractional estimates were rounded to integers")

    if args.min_count > 0:
        counts = filter_low_count(counts, min_count=args.min_count, min_samples=args.min_samples)
        print(
            f"  after filtering: {counts.attrs['n_features_after_filter']:,} features "
            f"(from {counts.attrs['n_features_before_filter']:,})"
        )

    print(counts.groupby("feature_type", observed=True)["feature_id"].nunique().to_string())
    _save(counts, Path(args.out))

    if args.flag_exonic:
        if not args.te_loci:
            raise ValueError("--flag-exonic requires --te-loci carrying exon_overlap_frac")
        te_loci = _read_table(Path(args.te_loci))
        if "exon_overlap_frac" not in te_loci.columns:
            raise ValueError(
                f"{args.te_loci} has no 'exon_overlap_frac' column; run "
                f"`dormite annotate` with --gtf so exon overlap is computed"
            )
        parts = partition_by_exon_overlap(counts, te_loci, max_exon_frac=args.max_exon_frac)
        out = Path(args.out)
        stem = out.name.split(".")[0]

        total = sum(int(p["count"].sum()) for p in parts.values())
        print(f"\nexon-overlap partition (threshold {args.max_exon_frac:g}):")
        if total == 0:
            print("  no te_locus counts to partition")
        for name, part in parts.items():
            signal = int(part["count"].sum())
            share = 100 * signal / total if total else 0.0
            n_loci = part["feature_id"].nunique()
            print(
                f"  {name:<12} {n_loci:>8,} loci  {signal:>14,} counts  ({share:5.2f}% of TE signal)"
            )
            _save(part, out.with_name(f"{stem}.{name}{''.join(out.suffixes)}"))
        if total and parts["exonic"]["feature_id"].nunique():
            exonic_share = 100 * int(parts["exonic"]["count"].sum()) / total
            n_exonic = parts["exonic"]["feature_id"].nunique()
            n_te = sum(p["feature_id"].nunique() for p in parts.values())
            print(
                f"  -> {n_exonic:,} of {n_te:,} loci ({100 * n_exonic / n_te:.2f}%) carry "
                f"{exonic_share:.2f}% of the TE signal."
            )
            print(
                "     Recompute any locus-level result on the 'clean' partition before "
                "believing it; a result that disappears was a gene result."
            )

    _write_provenance(Path(args.out).parent, "quant", vars(args), [Path(p) for p in args.input])
    print(f"wrote {args.out}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    counts = _read_table(Path(args.counts))
    results = []

    if args.signatures:
        from .scoring import signature_score

        sig = _read_signature(Path(args.signatures))
        results.append(
            signature_score(
                counts, up=sig.get("up", []), down=sig.get("down", []), name="dormancy_score"
            )
        )
        print(
            f"dormancy score from supplied signature "
            f"({len(sig.get('up', []))} up, {len(sig.get('down', []))} down)"
        )
    else:
        results.append(dormancy_score(counts))
        print(
            "dormancy score from built-in marker sets "
            "(see scoring.py provenance note: not a published classifier)"
        )

    try:
        results.append(adar_buffer_score(counts))
    except ValueError as exc:
        print(f"  adar_buffer skipped: {exc}", file=sys.stderr)

    if args.ir_pairs:
        pairs = _read_table(Path(args.ir_pairs))
        id_map = json.loads(Path(args.id_map).read_text()) if args.id_map else None
        try:
            results.append(ir_dsrna_load(counts, pairs, id_map=id_map))
        except ValueError as exc:
            print(f"  ir_dsrna_load skipped: {exc}", file=sys.stderr)

    table = combine_scores(results)
    for r in results:
        print(f"  {r.name}: {r.n_features_used}/{r.n_features_requested} features used")

    if args.permutations > 0 and not args.signatures:
        from .scoring import ARREST_MARKERS

        null = permutation_pvalue(
            counts, ARREST_MARKERS, n_permutations=args.permutations, seed=args.seed
        )
        _save(null, Path(args.out).parent / "permutation_null.tsv.gz")
        print(f"  permutation null written ({args.permutations} draws)")

    _save(table, Path(args.out))
    _write_provenance(Path(args.out).parent, "score", vars(args), [Path(args.counts)])
    print(f"wrote {args.out}")
    return 0


def cmd_de(args: argparse.Namespace) -> int:
    counts = _read_table(Path(args.counts))
    samples = _read_table(Path(args.samples))
    res = differential_expression(
        counts,
        samples,
        condition_col=args.condition_col,
        reference_level=args.reference,
        test_level=args.test,
        normalise_on=args.normalise_on,
    )
    print(f"contrast: {res.contrast}")
    print(f"normalised on: {res.reference_features_used}")
    print(f"features tested: {res.n_features:,} ({res.n_failed:,} failed to converge)")
    sig = res.significant(alpha=args.alpha)
    print(f"significant at FDR {args.alpha}: {len(sig):,}")
    if len(sig):
        print(sig.groupby("feature_type", observed=True).size().to_string())

    _save(res.table, Path(args.out))
    _save(
        res.size_factors.rename_axis("sample_id").reset_index(),
        Path(args.out).parent / "size_factors.tsv",
    )
    if args.export_deseq2:
        paths = export_for_deseq2(counts, samples, args.export_deseq2)
        print(f"exported DESeq2 inputs: {paths}")
    _write_provenance(
        Path(args.out).parent, "de", vars(args), [Path(args.counts), Path(args.samples)]
    )
    print(f"wrote {args.out}")
    return 0


def cmd_survival(args: argparse.Namespace) -> int:
    scores = _read_table(Path(args.scores))
    clinical = _read_table(Path(args.clinical))

    wide = scores.pivot_table(
        index="sample_id", columns="score_name", values="value", aggfunc="first"
    )
    merged = clinical.set_index("sample_id").join(wide, how="inner")
    print(f"matched {len(merged)} samples with both scores and clinical data")
    if len(merged) < 20:
        print(
            "  warning: fewer than 20 samples; survival estimates will be unstable", file=sys.stderr
        )

    covariates = args.covariates or [c for c in wide.columns if c in merged.columns]
    missing = [c for c in covariates if c not in merged.columns]
    if missing:
        raise SystemExit(f"covariate(s) not found after merge: {missing}")

    data = merged.dropna(subset=[*covariates, args.time_col, args.event_col])
    print(f"  complete cases: {len(data)} ({int(data[args.event_col].sum())} events)")

    res = cox_ph(data[covariates], data[args.time_col], data[args.event_col], tie_method=args.ties)
    summary = res.summary()
    print(f"\nCox proportional hazards ({res.tie_method} ties), n={res.n}, events={res.n_events}")
    print(summary.round(4).to_string())
    print(f"likelihood-ratio p = {res.likelihood_ratio_p:.3g}")

    ph = schoenfeld_test(res, data[covariates], data[args.time_col], data[args.event_col])
    print("\nproportional hazards check (scaled Schoenfeld residuals):")
    print(ph.round(4).to_string())
    violated = ph.index[ph["p"] < 0.05].tolist()
    if violated:
        print(
            f"  WARNING: non-proportional hazards for {violated}. The hazard ratio "
            f"for these is an average over follow-up, not a constant.",
            file=sys.stderr,
        )

    out_dir = Path(args.out).parent
    _save(summary.rename_axis("covariate").reset_index(), Path(args.out))
    _save(ph.rename_axis("covariate").reset_index(), out_dir / "ph_test.tsv")

    # Median split for a Kaplan-Meier view of the primary score.
    primary = covariates[0]
    grp = (data[primary] > data[primary].median()).map({True: "high", False: "low"})
    km = kaplan_meier(data[args.time_col], data[args.event_col], grp)
    lr = logrank_test(data[args.time_col], data[args.event_col], grp)
    print(f"\nmedian split on {primary}: log-rank chi2={lr['chi2']:.3f}, p={lr['p']:.3g}")
    curves = pd.concat(
        [
            pd.DataFrame(
                {
                    "group": k,
                    "time": v.time,
                    "survival": v.survival,
                    "se": v.se,
                    "n_risk": v.n_risk,
                    "n_events": v.n_events,
                }
            )
            for k, v in km.items()
        ],
        ignore_index=True,
    )
    _save(curves, out_dir / "km_curves.tsv.gz")
    _write_provenance(out_dir, "survival", vars(args), [Path(args.scores), Path(args.clinical)])
    print(f"wrote {args.out}")
    return 0


# ------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dormite",
        description=(
            "Transposable element programmes and inverted-repeat dsRNA potential "
            "in dormant cancer cells."
        ),
        epilog=(
            "dormiTE consumes locus-level TE counts from established quantifiers and "
            "ranks candidate RNA duplexes with a documented heuristic; it does not "
            "quantify TEs or fold RNA itself. See docs/ARCHITECTURE.md section 0."
        ),
    )
    p.add_argument("--version", action="version", version=f"dormite {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("annotate", help="parse RepeatMasker (+ GTF) into a TE locus table")
    a.add_argument("--rm-out", required=True, help="RepeatMasker .out or .out.gz")
    a.add_argument("--gtf", help="gene GTF, enabling exon-overlap annotation")
    a.add_argument("--chroms", nargs="*", help="restrict to these contigs")
    a.add_argument("--chrom-map", help="JSON mapping of accession to contig name")
    a.add_argument("--min-length", type=int, default=1)
    a.add_argument("--out", default="te_loci.parquet")
    a.set_defaults(func=cmd_annotate)

    i = sub.add_parser("irpairs", help="detect inverted-repeat element pairs")
    i.add_argument("--te-loci", required=True)
    i.add_argument("--family", nargs="*", help="restrict to these repeat families, e.g. Alu")
    i.add_argument("--max-gap", type=int, default=10_000)
    i.add_argument("--min-arm-len", type=int, default=100)
    i.add_argument("--max-partners", type=int, default=5, help="<=0 disables the cap")
    i.add_argument("--allow-mixed-family", action="store_true")
    i.add_argument("--transcripts", help="transcript table from `annotate --gtf`")
    i.add_argument("--exons", help="exon table, for intron/UTR classification")
    i.add_argument("--three-utr", help="3' UTR table from `annotate --gtf`")
    i.add_argument("--out", default="ir_pairs.parquet")
    i.set_defaults(func=cmd_irpairs)

    q = sub.add_parser("quant", help="read quantifier output into the canonical table")
    q.add_argument("--input", nargs="+", required=True)
    q.add_argument("--format", required=True, choices=QUANT_FORMATS)
    q.add_argument("--min-count", type=int, default=0)
    q.add_argument("--min-samples", type=int, default=2)
    q.add_argument(
        "--te-loci",
        help="TE locus table from `annotate --gtf`, carrying exon_overlap_frac",
    )
    q.add_argument(
        "--flag-exonic",
        action="store_true",
        help=(
            "split te_locus counts into clean/exonic/unannotated and report what "
            "share of TE signal falls on exon-overlapping loci; requires --te-loci"
        ),
    )
    q.add_argument(
        "--max-exon-frac",
        type=float,
        default=0.0,
        help="a locus is 'exonic' above this exonic fraction (default 0.0: any overlap)",
    )
    q.add_argument("--out", default="counts.parquet")
    q.set_defaults(func=cmd_quant)

    s = sub.add_parser("score", help="per-sample dormancy, IR-dsRNA load and ADAR buffering")
    s.add_argument("--counts", required=True)
    s.add_argument("--ir-pairs")
    s.add_argument("--id-map", help="JSON mapping of count feature_id to annotation te_id")
    s.add_argument("--signatures", help="JSON or TSV signature; strongly preferred over defaults")
    s.add_argument("--permutations", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="scores.tsv")
    s.set_defaults(func=cmd_score)

    d = sub.add_parser("de", help="differential expression over genes and TEs jointly")
    d.add_argument("--counts", required=True)
    d.add_argument("--samples", required=True)
    d.add_argument("--condition-col", default="condition")
    d.add_argument("--reference", required=True)
    d.add_argument("--test", required=True)
    d.add_argument("--normalise-on", default="gene")
    d.add_argument("--alpha", type=float, default=0.05)
    d.add_argument("--export-deseq2", help="also write DESeq2-ready inputs to this directory")
    d.add_argument("--out", default="de_results.tsv.gz")
    d.set_defaults(func=cmd_de)

    v = sub.add_parser("survival", help="Cox and Kaplan-Meier against scores")
    v.add_argument("--scores", required=True)
    v.add_argument("--clinical", required=True)
    v.add_argument("--covariates", nargs="*")
    v.add_argument("--time-col", default="time")
    v.add_argument("--event-col", default="event")
    v.add_argument("--ties", default="efron", choices=["efron", "breslow"])
    v.add_argument("--out", default="cox_summary.tsv")
    v.set_defaults(func=cmd_survival)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
