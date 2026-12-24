"""Parsers for repeat and gene annotation.

Two input formats matter: RepeatMasker ``.out`` (the authoritative TE annotation,
distributed by NCBI alongside each genome assembly) and GTF (gene models).

Coordinate convention is converted **here and nowhere else**. RepeatMasker emits
1-based inclusive coordinates; GTF likewise. Everything downstream of this module
is 0-based half-open, as declared in :mod:`dormite.schemas`. Fixing it in one
place is the only way to stop off-by-one errors breeding.
"""

from __future__ import annotations

import gzip
import io
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from .schemas import TE_LOCUS_TABLE, SchemaError

__all__ = [
    "GeneModels",
    "parse_repeatmasker_out",
    "read_gtf",
    "build_gene_models",
    "annotate_exon_overlap",
    "IntervalIndex",
]

# RepeatMasker writes 'C' for the complement strand, not '-'.
_RM_STRAND = {"+": "+", "C": "-", "-": "-"}

# Simple/low-complexity classes carry no retrotransposition or dsRNA biology and
# inflate the table by millions of rows. Excluded by default, never silently:
# the caller is told how many were dropped.
DEFAULT_EXCLUDED_CLASSES: tuple[str, ...] = (
    "Simple_repeat",
    "Low_complexity",
    "Satellite",
    "rRNA",
    "scRNA",
    "snRNA",
    "srpRNA",
    "tRNA",
    "RNA",
    "Unknown",
)


def _open_text(path: str | Path) -> IO[str]:
    """Open plain or gzipped text transparently."""
    p = Path(path)
    if p.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(p, "rb"), encoding="utf-8", errors="replace")
    return p.open("r", encoding="utf-8", errors="replace")


def _split_class_family(token: str) -> tuple[str, str]:
    """Split RepeatMasker's ``class/family`` token.

    ``SINE/Alu`` -> ``("SINE", "Alu")``. A token with no slash is both class and
    family (``Simple_repeat``). A token with several slashes keeps everything
    after the first as the family (``DNA/hAT-Charlie``).
    """
    if "/" in token:
        cls, _, fam = token.partition("/")
        return cls, fam
    return token, token


def parse_repeatmasker_out(
    path: str | Path,
    *,
    chroms: Iterable[str] | None = None,
    exclude_classes: Iterable[str] | None = DEFAULT_EXCLUDED_CLASSES,
    min_length: int = 1,
    chrom_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Parse a RepeatMasker ``.out`` file into a :data:`~dormite.schemas.TE_LOCUS_TABLE`.

    Parameters
    ----------
    path
        ``.out`` or ``.out.gz``.
    chroms
        Keep only these contigs (after ``chrom_map`` is applied). ``None`` keeps all.
    exclude_classes
        Repeat classes to drop. Defaults to simple/low-complexity/structural RNA
        classes, which carry none of the biology this package is about.
    min_length
        Drop elements shorter than this many bases.
    chrom_map
        Optional rename applied to the query sequence name, for turning RefSeq
        accessions (``NC_000001.11``) into chromosome names (``chr1``).

    Notes
    -----
    The parser is tolerant of the variable leading whitespace and the optional
    trailing ``*`` (which marks a lower-scoring overlapping match) that
    RepeatMasker emits, and skips its two- or three-line header. A line with
    fewer than 15 fields is reported rather than guessed at.
    """
    want = set(chroms) if chroms is not None else None
    drop_classes = set(exclude_classes or ())

    recs: list[tuple[str, int, int, str, str, str, str, float]] = []
    malformed: list[int] = []
    n_lines = 0
    n_excluded_class = 0
    n_short = 0

    with _open_text(path) as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            # Header lines start with 'SW', 'score', or are the dashed rule.
            first = line.split(maxsplit=1)[0]
            if not first.isdigit():
                continue
            n_lines += 1

            f = line.split()
            if len(f) < 15:
                if len(malformed) < 10:
                    malformed.append(lineno)
                continue

            chrom = f[4]
            if chrom_map:
                chrom = chrom_map.get(chrom, chrom)
            if want is not None and chrom not in want:
                continue

            cls_token = f[10]
            repeat_class, repeat_family = _split_class_family(cls_token)
            if repeat_class in drop_classes:
                n_excluded_class += 1
                continue

            start1 = int(f[5])
            end1 = int(f[6])
            start0 = start1 - 1  # 1-based inclusive -> 0-based inclusive
            end0 = end1  # 1-based inclusive -> 0-based exclusive
            if end0 - start0 < min_length:
                n_short += 1
                continue

            strand = _RM_STRAND.get(f[8])
            if strand is None:
                if len(malformed) < 10:
                    malformed.append(lineno)
                continue

            recs.append(
                (chrom, start0, end0, strand, f[9], repeat_class, repeat_family, float(f[1]))
            )

    if malformed:
        raise SchemaError(
            f"{path}: {len(malformed)}+ malformed RepeatMasker line(s), first at "
            f"line(s) {malformed}. Expected at least 15 whitespace-separated fields "
            f"with a strand of '+', 'C' or '-'."
        )

    df = pd.DataFrame.from_records(
        recs,
        columns=[
            "chrom",
            "start",
            "end",
            "strand",
            "repeat_name",
            "repeat_class",
            "repeat_family",
            "divergence_pct",
        ],
    )
    if df.empty:
        df = df.astype({"start": "int64", "end": "int64", "divergence_pct": "float64"})
    df["length"] = (df["end"] - df["start"]).astype("int64")
    df["te_id"] = _make_te_ids(df)
    df["strand"] = pd.Categorical(df["strand"], categories=["+", "-"])

    df = df[list(TE_LOCUS_TABLE.column_names)].reset_index(drop=True)
    df.attrs["n_records_read"] = n_lines
    df.attrs["n_excluded_by_class"] = n_excluded_class
    df.attrs["n_excluded_short"] = n_short
    return TE_LOCUS_TABLE.validate(df)


def _make_te_ids(df: pd.DataFrame) -> pd.Series:
    """Build stable, human-readable, unique locus identifiers.

    ``AluSx1|chr1:123-456|+`` is traceable back to the exact RepeatMasker record.
    Where RepeatMasker reports two records with identical name, position and
    strand, a ``#n`` suffix disambiguates rather than letting the uniqueness
    constraint fail on real input.
    """
    if df.empty:
        return pd.Series([], dtype="object")
    base = (
        df["repeat_name"].astype(str)
        + "|"
        + df["chrom"].astype(str)
        + ":"
        + df["start"].astype(str)
        + "-"
        + df["end"].astype(str)
        + "|"
        + df["strand"].astype(str)
    )
    dup = base.duplicated(keep=False)
    if dup.any():
        suffix = base.groupby(base).cumcount().astype(str)
        base = base.where(~dup, base + "#" + suffix)
    return base


# --------------------------------------------------------------------------
# GTF
# --------------------------------------------------------------------------

_ATTR_RE = re.compile(r'(\S+)\s+"([^"]*)"')


def _parse_attributes(attr: str) -> dict[str, str]:
    return dict(_ATTR_RE.findall(attr))


def read_gtf(
    path: str | Path,
    *,
    feature_types: Iterable[str] = ("exon", "CDS"),
    chroms: Iterable[str] | None = None,
    chrom_map: dict[str, str] | None = None,
    attributes: Iterable[str] = ("gene_id", "transcript_id", "gene_name"),
) -> pd.DataFrame:
    """Read selected features from a GTF into a tidy frame.

    Only the requested ``feature_types`` and ``attributes`` are retained, because
    a full human GTF is several million lines and holding all of it is pointless
    when three columns are needed.

    Returns 0-based half-open coordinates.
    """
    wanted_features = set(feature_types)
    want_chroms = set(chroms) if chroms is not None else None
    attr_keys = list(attributes)

    rows: list[tuple[object, ...]] = []
    with _open_text(path) as fh:
        for raw in fh:
            if not raw or raw[0] == "#":
                continue
            f = raw.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] not in wanted_features:
                continue
            chrom = f[0]
            if chrom_map:
                chrom = chrom_map.get(chrom, chrom)
            if want_chroms is not None and chrom not in want_chroms:
                continue
            attrs = _parse_attributes(f[8])
            rows.append(
                (
                    chrom,
                    int(f[3]) - 1,
                    int(f[4]),
                    f[6],
                    f[2],
                    *(attrs.get(k) for k in attr_keys),
                )
            )

    df = pd.DataFrame.from_records(
        rows, columns=["chrom", "start", "end", "strand", "feature", *attr_keys]
    )
    if df.empty:
        df = df.astype({"start": "int64", "end": "int64"})
    return df


@dataclass
class GeneModels:
    """Transcript-level gene models with derived 3' UTR intervals.

    Attributes
    ----------
    transcripts
        One row per transcript: ``transcript_id, gene_id, chrom, start, end, strand``.
        ``start``/``end`` span the outermost exons.
    exons
        One row per exon.
    three_utr
        One row per 3' UTR exonic block, derived as the exonic sequence
        downstream of the CDS end in transcript orientation. Empty for
        transcripts without annotated CDS.
    """

    transcripts: pd.DataFrame
    exons: pd.DataFrame
    three_utr: pd.DataFrame


def build_gene_models(gtf: pd.DataFrame) -> GeneModels:
    """Assemble transcript models from a frame produced by :func:`read_gtf`.

    3' UTRs are derived rather than read, because NCBI GTF does not annotate
    ``three_prime_utr`` features directly. For a ``+`` strand transcript the 3'
    UTR is the exonic region beyond the maximum CDS end; for ``-`` strand, the
    exonic region before the minimum CDS start.
    """
    exons = gtf[gtf["feature"] == "exon"].copy()
    cds = gtf[gtf["feature"] == "CDS"].copy()

    if exons.empty:
        empty = pd.DataFrame(
            columns=["transcript_id", "gene_id", "chrom", "start", "end", "strand"]
        ).astype({"start": "int64", "end": "int64"})
        return GeneModels(transcripts=empty, exons=exons, three_utr=empty.copy())

    tx = (
        exons.groupby("transcript_id", sort=True)
        .agg(
            gene_id=("gene_id", "first"),
            chrom=("chrom", "first"),
            start=("start", "min"),
            end=("end", "max"),
            strand=("strand", "first"),
        )
        .reset_index()
    )

    utr_rows: list[tuple[object, ...]] = []
    if not cds.empty:
        cds_bounds = (
            cds.groupby("transcript_id", sort=True)
            .agg(cds_start=("start", "min"), cds_end=("end", "max"))
            .reset_index()
        )
        ex = exons.merge(cds_bounds, on="transcript_id", how="inner")
        # Plus strand: exonic sequence at or beyond the CDS end.
        plus = ex[ex["strand"] == "+"]
        for r in plus.itertuples(index=False):
            s = max(r.start, r.cds_end)
            if s < r.end:
                utr_rows.append((r.transcript_id, r.gene_id, r.chrom, s, r.end, "+"))
        # Minus strand: exonic sequence at or before the CDS start.
        minus = ex[ex["strand"] == "-"]
        for r in minus.itertuples(index=False):
            e = min(r.end, r.cds_start)
            if r.start < e:
                utr_rows.append((r.transcript_id, r.gene_id, r.chrom, r.start, e, "-"))

    three_utr = pd.DataFrame.from_records(
        utr_rows, columns=["transcript_id", "gene_id", "chrom", "start", "end", "strand"]
    )
    if three_utr.empty:
        three_utr = three_utr.astype({"start": "int64", "end": "int64"})

    return GeneModels(transcripts=tx, exons=exons, three_utr=three_utr)


# --------------------------------------------------------------------------
# Interval indexing
# --------------------------------------------------------------------------


class IntervalIndex:
    """Per-contig interval index for fast containment and overlap queries.

    Implemented with sorted starts plus a running maximum of ends, which answers
    overlap queries in ``O(log n + k)`` without pulling in an interval-tree
    dependency. The running maximum is what makes it correct for nested
    intervals: a binary search on starts alone would miss a long interval that
    begins well before the query.
    """

    def __init__(self, df: pd.DataFrame, *, payload_cols: Iterable[str] = ()) -> None:
        self._by_chrom: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]] = {}
        cols = list(payload_cols)
        for chrom, sub in df.groupby("chrom", sort=False):
            sub = sub.sort_values("start", kind="mergesort")
            starts = sub["start"].to_numpy(dtype=np.int64)
            ends = sub["end"].to_numpy(dtype=np.int64)
            max_end = np.maximum.accumulate(ends)
            payload = sub[cols].reset_index(drop=True) if cols else sub.reset_index(drop=True)
            self._by_chrom[str(chrom)] = (starts, ends, max_end, payload)

    def contigs(self) -> list[str]:
        return sorted(self._by_chrom)

    def overlapping(self, chrom: str, start: int, end: int) -> np.ndarray:
        """Row positions of intervals overlapping ``[start, end)``."""
        entry = self._by_chrom.get(chrom)
        if entry is None:
            return np.empty(0, dtype=np.int64)
        starts, ends, max_end, _ = entry
        # Candidates begin before the query ends.
        hi = int(np.searchsorted(starts, end, side="left"))
        if hi == 0:
            return np.empty(0, dtype=np.int64)
        # Skip the prefix that cannot reach the query at all.
        lo = int(np.searchsorted(max_end[:hi], start, side="right"))
        if lo >= hi:
            return np.empty(0, dtype=np.int64)
        idx = np.arange(lo, hi, dtype=np.int64)
        keep = (ends[idx] > start) & (starts[idx] < end)
        return idx[keep]

    def payload(self, chrom: str) -> pd.DataFrame:
        entry = self._by_chrom.get(chrom)
        if entry is None:
            return pd.DataFrame()
        return entry[3]

    def arrays(self, chrom: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Raw ``(starts, ends, max_end)`` arrays for a contig, or ``None``.

        Exposed so that hot loops can work on numpy directly. Per-row pandas
        indexing inside a loop over millions of pairs costs tens of microseconds
        a row, which turns a genome-wide run from under a minute into most of an
        hour; this is the difference between a tool somebody uses and one they
        work around.
        """
        entry = self._by_chrom.get(chrom)
        if entry is None:
            return None
        return entry[0], entry[1], entry[2]

    def covered_fully(self, chrom: str, start: int, end: int) -> bool:
        """Whether ``[start, end)`` is entirely covered by indexed intervals."""
        return self.overlap_bp(chrom, start, end) == int(end - start)

    def touches(self, chrom: str, start: int, end: int) -> bool:
        """Whether ``[start, end)`` overlaps any indexed interval at all."""
        entry = self._by_chrom.get(chrom)
        if entry is None:
            return False
        starts, ends, max_end = entry[0], entry[1], entry[2]
        hi = int(np.searchsorted(starts, end, side="left"))
        if hi == 0:
            return False
        lo = int(np.searchsorted(max_end[:hi], start, side="right"))
        if lo >= hi:
            return False
        return bool(np.any((ends[lo:hi] > start) & (starts[lo:hi] < end)))

    def overlap_bp(self, chrom: str, start: int, end: int) -> int:
        """Total bases of ``[start, end)`` covered by indexed intervals.

        Overlapping indexed intervals are merged, so a base covered twice is
        counted once. Returning the raw sum instead would let a locus overlapped
        by ten transcripts of the same gene report ten times its own length.
        """
        idx = self.overlapping(chrom, start, end)
        if idx.size == 0:
            return 0
        entry = self._by_chrom[chrom]
        s = np.maximum(entry[0][idx], start)
        e = np.minimum(entry[1][idx], end)
        order = np.argsort(s, kind="mergesort")
        s, e = s[order], e[order]
        total = 0
        cur_s, cur_e = s[0], e[0]
        for i in range(1, len(s)):
            if s[i] > cur_e:
                total += int(cur_e - cur_s)
                cur_s, cur_e = s[i], e[i]
            else:
                cur_e = max(cur_e, e[i])
        total += int(cur_e - cur_s)
        return total


def annotate_exon_overlap(te_loci: pd.DataFrame, exons: pd.DataFrame) -> pd.DataFrame:
    """Add ``exon_overlap_bp`` and ``exon_overlap_frac`` to a TE locus table.

    This is how the package exposes the exon-overlap contamination that affects
    TE-only locus quantifiers: it does not correct the counts, it labels the loci
    so that any downstream result can be recomputed without them.
    """
    out = te_loci.copy()
    if out.empty:
        out["exon_overlap_bp"] = pd.Series([], dtype="int64")
        out["exon_overlap_frac"] = pd.Series([], dtype="float64")
        return out
    if exons.empty:
        out["exon_overlap_bp"] = np.zeros(len(out), dtype=np.int64)
        out["exon_overlap_frac"] = np.zeros(len(out), dtype=np.float64)
        return out

    index = IntervalIndex(exons)
    bp = np.fromiter(
        (
            index.overlap_bp(str(c), int(s), int(e))
            for c, s, e in zip(out["chrom"], out["start"], out["end"], strict=True)
        ),
        dtype=np.int64,
        count=len(out),
    )
    out["exon_overlap_bp"] = bp
    out["exon_overlap_frac"] = bp / out["length"].to_numpy(dtype=np.float64)
    return out


def iter_chrom_blocks(df: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield ``(chrom, block)`` with each block sorted by start.

    Sorting is ``mergesort`` (stable) so that the order of equal starts is the
    input order, making the whole pipeline deterministic.
    """
    for chrom, sub in df.groupby("chrom", sort=True):
        yield str(chrom), sub.sort_values(["start", "end"], kind="mergesort")
