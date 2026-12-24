#!/usr/bin/env python3
"""Fetch the SCAN-B breast cancer cohort (GEO GSE96058) for survival analysis.

SCAN-B is a population-based cohort of primary breast cancers with RNA-seq and
clinical follow-up. It is used here because it is the largest public breast
cancer RNA-seq dataset that carries outcome data in the same deposit, which is
what the survival stage of dormiTE needs.

What this script does
---------------------
1. Parses both platform series matrices into one clinical table, keeping
   survival time, event, and the established prognostic factors needed to
   adjust for them.
2. Streams the 564 MB gene expression matrix and keeps only the marker rows the
   scoring modules use, so the full matrix never has to be held in memory.

What this cohort cannot do
--------------------------
The deposit provides **overall survival**, not relapse-free or event-free
survival, and gene-level expression, not locus-level transposable element
counts. So it demonstrates the dormancy scoring and survival stages on real
patients, and it cannot demonstrate ``ir_dsrna_load``. See docs/RESULTS.md.

NCBI data is subject to NCBI's disclaimer and copyright notice:
https://www.ncbi.nlm.nih.gov/home/about/policies/
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import ssl
import sys
import urllib.request
from pathlib import Path

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058"
PLATFORMS = ("GPL11154", "GPL18573")
EXPR_FILE = "GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz"

# Fields kept from the series matrix. The prognostic factors are kept so the
# survival model can be adjusted for them: an unadjusted association with a
# proliferation-related score would be uninterpretable, because proliferation
# is already captured by grade and by PAM50 subtype.
WANTED = {
    "overall survival days": "time",
    "overall survival event": "event",
    "age at diagnosis": "age",
    "tumor size": "tumor_size",
    "lymph node status": "node_status",
    "er status": "er",
    "pgr status": "pgr",
    "her2 status": "her2",
    "ki67 status": "ki67",
    "nhg": "grade",
    "pam50 subtype": "pam50",
    "endocrine treated": "endocrine",
    "chemo treated": "chemo",
    "instrument model": "instrument",
}


def ssl_context() -> ssl.SSLContext:
    for var in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
        p = os.environ.get(var)
        if p and Path(p).exists():
            return ssl.create_default_context(cafile=p)
    fallback = Path.home() / ".ccr" / "ca-bundle.crt"
    if fallback.exists():
        return ssl.create_default_context(cafile=str(fallback))
    return ssl.create_default_context()


def open_url(url: str, ctx: ssl.SSLContext):
    req = urllib.request.Request(url, headers={"User-Agent": "dormite-fetch"})
    return urllib.request.urlopen(req, context=ctx, timeout=900)


def parse_series_matrix(text: str) -> list[dict[str, str]]:
    """Turn one series matrix into a list of per-sample dicts."""
    titles: list[str] = []
    chars: list[list[str]] = []
    for line in text.split("\n"):
        if line.startswith("!Sample_geo_accession"):
            titles = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            chars.append([v.strip('"') for v in line.rstrip("\n").split("\t")[1:]])
        elif line.startswith("!Sample_title"):
            sample_titles = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]

    rows: list[dict[str, str]] = []
    for i, gsm in enumerate(titles):
        rec: dict[str, str] = {"gsm": gsm, "sample_id": sample_titles[i]}
        for row in chars:
            if i >= len(row) or ":" not in row[i]:
                continue
            key, _, value = row[i].partition(":")
            key = key.strip().lower()
            if key in WANTED:
                rec[WANTED[key]] = value.strip()
        rows.append(rec)
    return rows


def fetch_clinical(out_dir: Path, ctx: ssl.SSLContext) -> Path:
    rows: list[dict[str, str]] = []
    for plat in PLATFORMS:
        url = f"{BASE}/matrix/GSE96058-{plat}_series_matrix.txt.gz"
        print(f"  reading {plat} ...", end=" ", flush=True)
        with open_url(url, ctx) as r:
            text = gzip.decompress(r.read()).decode("utf-8", "replace")
        part = parse_series_matrix(text)
        print(f"{len(part)} samples")
        rows.extend(part)

    cols = ["gsm", "sample_id", *sorted(set(WANTED.values()))]
    path = out_dir / "scanb_clinical.tsv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path} ({len(rows)} samples)")
    return path


def fetch_markers(out_dir: Path, ctx: ssl.SSLContext, genes: set[str]) -> Path:
    """Stream the expression matrix, keeping only the requested gene rows.

    The file is 564 MB compressed and several gigabytes expanded. Streaming it
    line by line and discarding everything else keeps peak memory in the low
    tens of megabytes, which matters because the alternative needs a machine
    most students do not have.
    """
    url = f"{BASE}/suppl/{EXPR_FILE}"
    path = out_dir / "scanb_marker_expression.tsv.gz"
    kept = 0
    seen = 0
    wanted_upper = {g.upper() for g in genes}

    print(f"  streaming {EXPR_FILE} (564 MB) ...")
    with (
        open_url(url, ctx) as resp,
        gzip.GzipFile(fileobj=resp) as gz,
        gzip.open(path, "wt") as out,
    ):
        reader = io.TextIOWrapper(gz, encoding="utf-8", errors="replace")
        out.write(reader.readline().replace(",", "\t"))
        for line in reader:
            seen += 1
            name, _, _rest = line.partition(",")
            if name.strip('"').upper() in wanted_upper:
                out.write(line.replace(",", "\t"))
                kept += 1
            if seen % 5000 == 0:
                print(f"    {seen:,} rows scanned, {kept} kept", end="\r", flush=True)
    print(f"\n  wrote {path}: {kept} marker genes from {seen:,} rows")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--clinical-only", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ctx = ssl_context()

    print("SCAN-B (GSE96058)")
    fetch_clinical(out, ctx)

    if not args.clinical_only:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        from dormite.scoring import (
            ARREST_MARKERS,
            DSRNA_SENSORS,
            INTERFERON_STIMULATED,
            PROLIFERATION_MARKERS,
            RNA_EDITING_DECAY,
        )

        genes = set(
            ARREST_MARKERS
            + PROLIFERATION_MARKERS
            + DSRNA_SENSORS
            + RNA_EDITING_DECAY
            + INTERFERON_STIMULATED
        )
        fetch_markers(out, ctx, genes)

    print("\nNCBI data is subject to NCBI's disclaimer and copyright notice:")
    print("  https://www.ncbi.nlm.nih.gov/home/about/policies/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
