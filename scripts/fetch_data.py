#!/usr/bin/env python3
"""Download and checksum every external input the pipeline needs.

This is the only part of dormiTE that touches the network. Everything else is a
pure function of files on disk, so that a result cannot silently change because
a remote file did.

Each file is recorded in ``data/manifest.json`` with its URL, size, SHA-256 and
retrieval time. That manifest is committed; the data is not. A reader can
therefore verify they fetched exactly the same bytes without the repository
redistributing anyone else's data.

Sources
-------
NCBI distributes RepeatMasker output and gene annotation alongside every genome
assembly, so both the TE annotation and the gene models come from one versioned
release. GEO supplementary files are fetched by accession.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path

NCBI_GENOMES = "https://ftp.ncbi.nlm.nih.gov/genomes/all"
GEO_SERIES = "https://ftp.ncbi.nlm.nih.gov/geo/series"

# Default GEO files: the validation dataset of docs/RESULTS.md.
DEFAULT_GEO_FILES = (
    "GSE231776/suppl/GSE231776_telescope_combined_cntTable.txt.gz",
    "GSE231776/suppl/GSE231776_TEtranscripts_combined_cntTable.txt.gz",
)


def _ssl_context() -> ssl.SSLContext:
    """Honour a corporate/CA bundle if one is configured."""
    for var in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
        path = os.environ.get(var)
        if path and Path(path).exists():
            return ssl.create_default_context(cafile=path)
    fallback = Path.home() / ".ccr" / "ca-bundle.crt"
    if fallback.exists():
        return ssl.create_default_context(cafile=str(fallback))
    return ssl.create_default_context()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, ctx: ssl.SSLContext, *, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  cached   {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "dormite-fetch"})
    with urllib.request.urlopen(req, context=ctx, timeout=900) as r, tmp.open("wb") as fh:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            fh.write(chunk)
    tmp.replace(dest)
    print(f"  fetched  {dest.name} ({dest.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s)")
    return dest


def accession_url(assembly: str) -> str:
    """Build the NCBI directory URL for an assembly accession.

    ``GCF_000001405.40_GRCh38.p14`` -> ``.../GCF/000/001/405/GCF_..._GRCh38.p14/``
    """
    acc = assembly.split("_")[0] + "_" + assembly.split("_")[1]
    prefix, digits = acc.split("_")
    if len(digits.split(".")[0]) != 9:
        raise ValueError(f"unexpected accession form: {acc}")
    d = digits.split(".")[0]
    return f"{NCBI_GENOMES}/{prefix}/{d[0:3]}/{d[3:6]}/{d[6:9]}/{assembly}/"


def build_chrom_map(report: Path, out: Path) -> int:
    """Write the RefSeq-accession to chromosome-name map from an assembly report."""
    mapping: dict[str, str] = {}
    with report.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 7:
                continue
            seq_role, assigned, refseq_acc = f[1], f[2], f[6]
            if seq_role == "assembled-molecule" and refseq_acc not in ("na", ""):
                mapping[refseq_acc] = f"chr{assigned}" if assigned != "na" else f[0]
    out.write_text(json.dumps(mapping, indent=2, sort_keys=True))
    return len(mapping)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assembly", default="GCF_000001405.40_GRCh38.p14")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument(
        "--geo",
        nargs="*",
        default=list(DEFAULT_GEO_FILES),
        help="GEO paths as ACCESSION/suppl/FILENAME",
    )
    ap.add_argument("--skip-geo", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    ctx = _ssl_context()
    manifest: list[dict[str, object]] = []

    base = accession_url(args.assembly)
    print(f"assembly: {args.assembly}")
    targets = {
        f"{args.assembly}_assembly_report.txt": "assembly_report.txt",
        f"{args.assembly}_rm.out.gz": "rm.out.gz",
        f"{args.assembly}_genomic.gtf.gz": "genomic.gtf.gz",
    }
    for remote, local in targets.items():
        path = download(base + remote, out / local, ctx, force=args.force)
        manifest.append(
            {
                "url": base + remote,
                "local": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_of(path),
                "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )

    n = build_chrom_map(out / "assembly_report.txt", out / "chrom_map.json")
    print(f"  wrote chrom_map.json ({n} assembled molecules)")

    if not args.skip_geo:
        print("GEO supplementary files:")
        for rel in args.geo:
            acc = rel.split("/")[0]
            stub = acc[:-3] + "nnn"
            url = f"{GEO_SERIES}/{stub}/{rel}"
            path = download(url, out / Path(rel).name, ctx, force=args.force)
            manifest.append(
                {
                    "url": url,
                    "local": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_of(path),
                    "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nmanifest: {out / 'manifest.json'} ({len(manifest)} files)")
    print("NCBI data is subject to NCBI's disclaimer and copyright notice:")
    print("  https://www.ncbi.nlm.nih.gov/home/about/policies/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
