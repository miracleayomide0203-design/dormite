"""Readers that turn quantifier output into one canonical count table.

Supported inputs
----------------
``telescope_matrix``
    A combined locus-level matrix (features x samples), as deposited by studies
    running Telescope across a series.
``telescope_report``
    Telescope's native per-sample ``*-telescope_report.tsv``.
``tetranscripts``
    TEtranscripts' combined gene+TE-subfamily count table. Gene and TE rows share
    one file and are told apart by identifier shape.
``telocal``
    TElocal's combined gene + TE-locus table.
``majec``
    MAJEC's locus-level TE table or its DESeq2-ready matrices.
``squire``
    SQuIRE ``*_TEcounts.txt``.

Why long format
---------------
The canonical representation is long (``feature_id, feature_type, sample_id,
count``) and not a wide matrix. Wide matrices make the gene/TE join, the
exon-overlap partition and per-sample aggregation into reshaping problems, and
reshaping problems are where silent misalignment between features and samples
happens. Wide output is a view, produced only at the end by :func:`to_wide`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .annotation import _open_text
from .schemas import COUNT_TABLE, SchemaError

__all__ = [
    "QUANT_FORMATS",
    "classify_feature_ids",
    "cpm",
    "filter_low_count",
    "load_counts",
    "partition_by_exon_overlap",
    "read_count_matrix",
    "read_squire",
    "read_telescope_report",
    "to_wide",
]

QuantFormat = Literal[
    "telescope_matrix", "telescope_report", "tetranscripts", "telocal", "majec", "squire"
]

QUANT_FORMATS: tuple[str, ...] = (
    "telescope_matrix",
    "telescope_report",
    "tetranscripts",
    "telocal",
    "majec",
    "squire",
)

# HTSeq-style bookkeeping rows that quantifiers emit alongside real features.
# They are library statistics, not features, and summing them into a total would
# corrupt every normalisation downstream.
NON_FEATURE_ROWS: tuple[str, ...] = (
    "__no_feature",
    "__ambiguous",
    "__too_low_aQual",
    "__not_aligned",
    "__alignment_not_unique",
    "__no_hits",
    "no_feature",
    "ambiguous",
)

# TEtranscripts writes TE subfamilies as ``name:family:class``.
_SUBFAMILY_RE = re.compile(r"^[^:]+:[^:]+:[^:]+$")
# Ensembl / NCBI gene accessions.
_GENE_ACCESSION_RE = re.compile(r"^(ENS[A-Z]*G\d{6,}|LOC\d+|GeneID:\d+)")
# HGNC-style gene symbols: upper case, no separators beyond a hyphen, short.
# By convention repeat subfamily names are mixed case (AluSx1, L1PA2, MIRb) while
# HGNC symbols are upper case, which is what makes this discriminator work most
# of the time -- see the caveat in classify_feature_ids.
_GENE_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9]{1,9}(-[A-Z0-9]{1,6})?$")


def classify_feature_ids(ids: Iterable[str]) -> np.ndarray:
    """Label each identifier as ``gene``, ``te_subfamily`` or ``te_locus``.

    Rules, applied in order:

    1. ``name:family:class`` with exactly three colon-separated fields is a TE
       subfamily — TEtranscripts' convention.
    2. An Ensembl or NCBI gene accession (``ENSG...``, ``LOC...``, ``GeneID:...``)
       is a gene.
    3. A short, all-upper-case token such as ``CDKN1A`` or ``HLA-A`` is an
       HGNC-style gene symbol.
    4. Anything else is a TE locus, because locus identifiers are free-form
       strings chosen by the quantifier (``L1FLnI_10p11.22u``,
       ``AluSx1|chr1:1000-1300|+``) and cannot be matched by pattern.

    **Caveat, stated because it can bite.** Rule 3 leans on the convention that
    repeat subfamily names are mixed case while gene symbols are upper case. A
    bare upper-case repeat name in a count matrix — ``L1HS`` or ``MIR`` with no
    ``:family:class`` suffix — is genuinely ambiguous and will be called a gene.
    When a file breaks the convention, force the issue with
    ``load_counts(..., feature_type=...)`` or ``read_count_matrix(...,
    feature_type=...)`` rather than relying on the heuristic. The resulting
    counts per type are printed by the CLI so a mis-call is visible immediately.
    """
    labels: list[str] = []
    for raw in ids:
        s = str(raw)
        if _SUBFAMILY_RE.match(s):
            labels.append("te_subfamily")
        elif _GENE_ACCESSION_RE.match(s) or _GENE_SYMBOL_RE.match(s):
            labels.append("gene")
        else:
            labels.append("te_locus")
    return np.asarray(labels, dtype=object)


def read_count_matrix(
    path: str | Path,
    *,
    feature_type: str | None = None,
    id_column: str | int = 0,
    sep: str = "\t",
    drop_non_features: bool = True,
) -> pd.DataFrame:
    """Read a features-by-samples count matrix into the canonical long table.

    Parameters
    ----------
    feature_type
        Force a single feature type for every row. ``None`` runs
        :func:`classify_feature_ids`, which is what mixed gene+TE files need.
    id_column
        Name or position of the identifier column.
    drop_non_features
        Remove HTSeq bookkeeping rows. Their totals are reported in
        ``df.attrs["non_feature_totals"]`` rather than discarded unseen, because
        the unassigned fraction is a genuine quality signal for repeat
        quantification.
    """
    with _open_text(path) as fh:
        wide = pd.read_csv(fh, sep=sep)

    if wide.shape[1] < 2:
        raise SchemaError(
            f"{path}: expected an identifier column plus at least one sample column, "
            f"got columns {list(wide.columns)}"
        )

    id_name = wide.columns[id_column] if isinstance(id_column, int) else id_column
    if id_name not in wide.columns:
        raise SchemaError(f"{path}: identifier column {id_name!r} not present")

    wide = wide.rename(columns={id_name: "feature_id"})
    wide["feature_id"] = wide["feature_id"].astype(str)

    sample_cols = [c for c in wide.columns if c != "feature_id"]
    non_numeric = [c for c in sample_cols if not pd.api.types.is_numeric_dtype(wide[c])]
    if non_numeric:
        raise SchemaError(
            f"{path}: non-numeric sample column(s) {non_numeric}. A count matrix must "
            f"hold integers; check that the identifier column was detected correctly."
        )

    is_bookkeeping = wide["feature_id"].isin(NON_FEATURE_ROWS)
    totals = (
        wide.loc[is_bookkeeping].set_index("feature_id")[sample_cols].sum(axis=1).to_dict()
        if is_bookkeeping.any()
        else {}
    )
    if drop_non_features and is_bookkeeping.any():
        wide = wide.loc[~is_bookkeeping]

    if wide["feature_id"].duplicated().any():
        dupes = wide.loc[wide["feature_id"].duplicated(), "feature_id"].unique()[:5]
        raise SchemaError(f"{path}: duplicate feature identifier(s), e.g. {list(dupes)}")

    long = wide.melt(id_vars="feature_id", var_name="sample_id", value_name="count")

    if (long["count"] < 0).any():
        raise SchemaError(f"{path}: negative counts present; this is not a raw count matrix")

    frac = long["count"] % 1
    if np.any(frac.to_numpy() != 0):
        # Estimated counts (RSEM, salmon, Telescope final_count) are legitimately
        # fractional. Rounding is correct here but must be announced.
        long["count"] = np.rint(long["count"].to_numpy())
        rounded = True
    else:
        rounded = False
    long["count"] = long["count"].astype("int64")

    long["feature_type"] = (
        np.full(len(long), feature_type, dtype=object)
        if feature_type is not None
        else classify_feature_ids(long["feature_id"])
    )
    long["feature_type"] = pd.Categorical(
        long["feature_type"], categories=["te_locus", "te_subfamily", "gene"]
    )

    out = long[list(COUNT_TABLE.column_names)].reset_index(drop=True)
    out.attrs["non_feature_totals"] = totals
    out.attrs["counts_were_rounded"] = rounded
    out.attrs["source"] = str(path)
    return COUNT_TABLE.validate(out)


def read_telescope_report(path: str | Path, sample_id: str | None = None) -> pd.DataFrame:
    """Read Telescope's native per-sample report.

    The file carries a ``## RunInfo`` comment line, then a header with
    ``transcript`` and several count columns. ``final_count`` — the
    post-reassignment estimate — is the one to use; ``unique_count`` ignores the
    multi-mapping reads that are the entire point of running Telescope.
    """
    sid = sample_id or Path(path).name.split(".")[0]
    with _open_text(path) as fh:
        df = pd.read_csv(fh, sep="\t", comment="#")

    if "transcript" not in df.columns:
        raise SchemaError(f"{path}: Telescope report must contain a 'transcript' column")
    count_col = "final_count" if "final_count" in df.columns else None
    if count_col is None:
        raise SchemaError(
            f"{path}: no 'final_count' column; columns are {list(df.columns)}. "
            f"Telescope's reassigned estimate is required."
        )

    df = df[~df["transcript"].isin(NON_FEATURE_ROWS)]
    out = pd.DataFrame(
        {
            "feature_id": df["transcript"].astype(str),
            "feature_type": pd.Categorical(
                ["te_locus"] * len(df), categories=["te_locus", "te_subfamily", "gene"]
            ),
            "sample_id": sid,
            "count": np.rint(df[count_col].to_numpy()).astype("int64"),
        }
    )
    return COUNT_TABLE.validate(out.reset_index(drop=True))


def read_squire(path: str | Path) -> pd.DataFrame:
    """Read a SQuIRE ``*_TEcounts.txt`` table.

    SQuIRE identifies a locus by its coordinates plus subfamily, which are
    combined here into a single ``feature_id`` so that the canonical table has
    one key per feature.
    """
    with _open_text(path) as fh:
        df = pd.read_csv(fh, sep="\t")
    needed = {"TE_chr", "TE_start", "TE_stop", "TE_name", "tot_counts"}
    missing = needed - set(df.columns)
    if missing:
        raise SchemaError(f"{path}: SQuIRE table missing column(s) {sorted(missing)}")
    sample = df["Sample"].iloc[0] if "Sample" in df.columns and len(df) else Path(path).stem
    out = pd.DataFrame(
        {
            "feature_id": (
                df["TE_name"].astype(str)
                + "|"
                + df["TE_chr"].astype(str)
                + ":"
                + df["TE_start"].astype(str)
                + "-"
                + df["TE_stop"].astype(str)
            ),
            "feature_type": pd.Categorical(
                ["te_locus"] * len(df), categories=["te_locus", "te_subfamily", "gene"]
            ),
            "sample_id": str(sample),
            "count": np.rint(df["tot_counts"].to_numpy()).astype("int64"),
        }
    )
    return COUNT_TABLE.validate(out.reset_index(drop=True))


def load_counts(path: str | Path, fmt: QuantFormat, **kwargs: object) -> pd.DataFrame:
    """Dispatch to the reader for ``fmt``."""
    if fmt == "telescope_matrix":
        return read_count_matrix(path, feature_type="te_locus", **kwargs)  # type: ignore[arg-type]
    if fmt == "telescope_report":
        return read_telescope_report(path, **kwargs)  # type: ignore[arg-type]
    if fmt in ("tetranscripts", "telocal", "majec"):
        # Mixed gene + TE files: let the identifiers decide.
        return read_count_matrix(path, feature_type=None, **kwargs)  # type: ignore[arg-type]
    if fmt == "squire":
        return read_squire(path)
    raise ValueError(f"unknown quantifier format {fmt!r}; expected one of {QUANT_FORMATS}")


# --------------------------------------------------------------------------
# Views and transforms
# --------------------------------------------------------------------------


def to_wide(counts: pd.DataFrame, feature_type: str | None = None) -> pd.DataFrame:
    """Pivot the canonical table to features x samples.

    Missing combinations become 0, which is the correct fill for counts; a NaN
    here would silently become a dropped sample in most downstream models.
    """
    df = counts if feature_type is None else counts[counts["feature_type"] == feature_type]
    wide = df.pivot_table(
        index="feature_id", columns="sample_id", values="count", aggfunc="sum", fill_value=0
    )
    wide.columns.name = None
    return wide.sort_index()


def filter_low_count(
    counts: pd.DataFrame, *, min_count: int = 10, min_samples: int = 2
) -> pd.DataFrame:
    """Drop features not reaching ``min_count`` in at least ``min_samples``.

    Independent filtering before testing raises power by shrinking the multiple
    testing burden, and for repeat features it also removes the long tail of loci
    carrying a handful of ambiguously assigned reads.
    """
    if counts.empty:
        return counts
    passing = (
        counts.assign(ok=counts["count"] >= min_count)
        .groupby("feature_id", observed=True)["ok"]
        .sum()
    )
    keep = set(passing[passing >= min_samples].index)
    out = counts[counts["feature_id"].isin(keep)].reset_index(drop=True)
    out.attrs.update(counts.attrs)
    out.attrs["n_features_before_filter"] = int(counts["feature_id"].nunique())
    out.attrs["n_features_after_filter"] = int(out["feature_id"].nunique())
    return out


def cpm(counts: pd.DataFrame, *, log: bool = False, prior: float = 1.0) -> pd.DataFrame:
    """Counts per million, computed per sample over **all** features present.

    The library size is the total of the features in the table, so a table
    filtered to TE loci alone gives TE-relative CPM. That is usually not what is
    wanted: normalise before subsetting, not after. The denominator used is
    recorded in ``attrs['library_sizes']`` so the choice is auditable.
    """
    if counts.empty:
        return counts.assign(cpm=pd.Series(dtype="float64"))
    lib = counts.groupby("sample_id", observed=True)["count"].sum()
    if (lib == 0).any():
        bad = list(lib[lib == 0].index)
        raise SchemaError(f"sample(s) {bad} have zero total counts; cannot compute CPM")
    out = counts.copy()
    scale = out["sample_id"].map(lib).to_numpy(dtype=np.float64)
    values = out["count"].to_numpy(dtype=np.float64) * 1e6 / scale
    out["cpm"] = np.log2(values + prior) if log else values
    out.attrs.update(counts.attrs)
    out.attrs["library_sizes"] = lib.to_dict()
    return out


def partition_by_exon_overlap(
    counts: pd.DataFrame,
    te_loci: pd.DataFrame,
    *,
    max_exon_frac: float = 0.0,
) -> dict[str, pd.DataFrame]:
    """Split TE-locus counts into exon-overlapping and exon-free sets.

    Locus-level TE quantifiers that model TE features alone, without the
    competing gene annotation, attribute a disproportionate share of TE signal to
    the small minority of loci that sit inside gene exons — a published figure of
    roughly 40% of total TE signal to them. Measured against the NCBI GRCh38.p14
    exon annotation, only 2.90% of Alu and 2.69% of L1 loci overlap an exon at
    all (docs/RESULTS.md section 2.3), so a few per cent of loci absorb a large
    share of the signal. This function does not
    repair that. It separates the two sets so that any downstream result can be
    recomputed without the contaminated loci, which is the only way to tell a TE
    result from a gene result wearing a TE label.

    Returns a dict with keys ``clean``, ``exonic`` and ``unannotated``.
    """
    if "exon_overlap_frac" not in te_loci.columns:
        raise ValueError(
            "te_loci must carry 'exon_overlap_frac'; run annotation.annotate_exon_overlap first"
        )
    frac = te_loci.set_index("te_id")["exon_overlap_frac"]
    te_rows = counts[counts["feature_type"] == "te_locus"]
    mapped = te_rows["feature_id"].map(frac)

    return {
        "clean": te_rows[mapped.notna() & (mapped <= max_exon_frac)].reset_index(drop=True),
        "exonic": te_rows[mapped.notna() & (mapped > max_exon_frac)].reset_index(drop=True),
        "unannotated": te_rows[mapped.isna()].reset_index(drop=True),
    }
