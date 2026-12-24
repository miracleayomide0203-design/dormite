#!/usr/bin/env python3
"""Assemble a pipeline run into one readable markdown summary.

Reads whatever the run produced and reports it, including the things that went
wrong. A report that only renders when every stage succeeded is a report nobody
can debug from.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, sep="\t")
    except Exception as exc:  # pragma: no cover - reported, not raised
        print(f"  could not read {path}: {exc}", file=sys.stderr)
        return None


def _section_provenance(results: Path) -> list[str]:
    out = ["## Provenance", ""]
    records = sorted(results.rglob("provenance_*.json"))
    if not records:
        out += ["No provenance records found.", ""]
        return out
    out += ["| stage | version | inputs | first input SHA-256 |", "|---|---|---|---|"]
    for r in records:
        try:
            d = json.loads(r.read_text())
        except Exception:
            continue
        first = d["inputs"][0]["sha256"][:16] + "..." if d.get("inputs") else "-"
        out.append(
            f"| {d['stage']} | {d['dormite_version']} | {len(d.get('inputs', []))} | `{first}` |"
        )
    out.append("")
    return out


def _section_pairs(results: Path) -> list[str]:
    df = _read(results / "irpairs" / "ir_pairs.tsv.gz")
    if df is None or df.empty:
        return ["## Inverted-repeat pairs", "", "No pair table produced.", ""]
    out = ["## Inverted-repeat pairs", "", f"**{len(df):,} pairs.**", ""]
    if "transcript_context" in df.columns:
        out += ["| context | pairs | share |", "|---|---:|---:|"]
        for k, v in df["transcript_context"].value_counts().items():
            out.append(f"| {k} | {v:,} | {100 * v / len(df):.2f}% |")
        out.append("")
    if "duplex_score" in df.columns:
        out.append(
            f"Median duplex score {df['duplex_score'].median():.4f}; "
            f"median gap {df['gap_bp'].median():,.0f} bp."
        )
        out.append("")
        out.append(
            "> `duplex_score` is a monotone ranking heuristic over arm length, gap, "
            "divergence and family identity. It is not a free energy."
        )
        out.append("")
    return out


def _section_de(results: Path) -> list[str]:
    df = _read(results / "de" / "de_results.tsv.gz")
    if df is None or df.empty:
        return ["## Differential expression", "", "No DE table produced.", ""]
    out = ["## Differential expression", ""]
    tested = df.dropna(subset=["log2_fold_change"])
    out += [
        "| feature type | tested | median log2FC | % up | FDR<0.05 |",
        "|---|---:|---:|---:|---:|",
    ]
    for ftype, grp in tested.groupby("feature_type", observed=True):
        sig = int((grp["padj"] < 0.05).sum())
        out.append(
            f"| {ftype} | {len(grp):,} | {grp['log2_fold_change'].median():+.3f} | "
            f"{100 * (grp['log2_fold_change'] > 0).mean():.1f}% | {sig:,} |"
        )
    out.append("")
    n_fail = int((~df["converged"].astype(bool)).sum()) if "converged" in df else 0
    if n_fail:
        out += [f"{n_fail:,} feature(s) did not converge and are reported as NaN.", ""]
    return out


def _section_scores(results: Path) -> list[str]:
    df = _read(results / "score" / "scores.tsv")
    if df is None or df.empty:
        return ["## Per-sample scores", "", "No score table produced.", ""]
    out = [
        "## Per-sample scores",
        "",
        "| score | n samples | median | min | max | features used |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, grp in df.groupby("score_name", observed=True):
        out.append(
            f"| {name} | {len(grp)} | {grp['value'].median():.4f} | {grp['value'].min():.4f} | "
            f"{grp['value'].max():.4f} | {int(grp['n_features_used'].iloc[0])} |"
        )
    out.append("")
    null = _read(results / "score" / "permutation_null.tsv.gz")
    if null is not None and not null.empty:
        out += [
            f"Permutation null: {int(null['n_permutations'].iloc[0]):,} draws, "
            f"median empirical p = {null['p_empirical'].median():.4f}.",
            "",
        ]
    return out


def _section_survival(results: Path) -> list[str]:
    cox = _read(results / "survival" / "cox_summary.tsv")
    if cox is None or cox.empty:
        return ["## Survival", "", "No survival result produced.", ""]
    out = ["## Survival", "", "### Cox proportional hazards", ""]
    out.append(cox.round(4).to_markdown(index=False))
    out.append("")
    ph = _read(results / "survival" / "ph_test.tsv")
    if ph is not None and not ph.empty:
        out += ["### Proportional-hazards check", "", ph.round(4).to_markdown(index=False), ""]
        bad = ph.loc[ph["p"] < 0.05, "covariate"].tolist() if "p" in ph.columns else []
        if bad:
            out += [
                f"> **Non-proportional hazards for {', '.join(map(str, bad))}.** The hazard "
                "ratio for these covariates is an average over follow-up, not a constant. "
                "Late-acting effects are exactly what a dormancy biomarker may produce.",
                "",
            ]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/report.md")
    args = ap.parse_args(argv)

    results = Path(args.results_dir)
    lines = [
        "# dormiTE run report",
        "",
        "Generated by `scripts/build_report.py`. Every figure here is derived from "
        "the tables in this results directory; nothing is quoted from a paper.",
        "",
    ]
    lines += _section_pairs(results)
    lines += _section_de(results)
    lines += _section_scores(results)
    lines += _section_survival(results)
    lines += _section_provenance(results)
    lines += [
        "## Scope reminder",
        "",
        "dormiTE consumes locus-level TE counts from established quantifiers and ranks "
        "candidate duplexes with a documented heuristic. It does not quantify TEs and "
        "does not fold RNA. See `docs/ARCHITECTURE.md` section 0.",
        "",
    ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
