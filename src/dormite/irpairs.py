"""Detection and scoring of inverted-repeat element pairs.

Biological motivation
---------------------
Two transposable elements of the same family, lying close together on the same
transcript but in **opposite orientations**, can fold back on themselves once
transcribed and form an intramolecular RNA duplex. For *Alu* elements this
configuration (the inverted-repeat *Alu*, or IR-*Alu*) is the dominant source of
the immunogenic double-stranded RNA that activates MDA5 and drives the "viral
mimicry" interferon response in cancer cells. ADAR1 edits and destabilises these
duplexes, which is why IR-*Alu* load and ADAR1 dependency travel together.

What this module does and does not do
-------------------------------------
It enumerates *candidate* pairs from a repeat annotation and ranks them with a
transparent, monotone heuristic. It is **not** an RNA folding calculation and
makes no claim to be one. Where free energy is needed, the emitted coordinates
are the input to ``RNAduplex``, ``einverted`` or ``dsRNAscan``; this package does
not reimplement them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

from .annotation import GeneModels, IntervalIndex
from .schemas import IR_PAIR_TABLE

__all__ = [
    "IrPairParams",
    "find_ir_pairs",
    "duplex_score",
    "assign_transcript_context",
    "_brute_force_pairs",
]

TranscriptContext = Literal["shared_3utr", "shared_intron", "shared_transcript", "intergenic"]


@dataclass(frozen=True)
class IrPairParams:
    """Parameters controlling pair detection and scoring.

    Defaults are chosen from the IR-*Alu* literature rather than tuned:

    ``max_gap`` 10 kb
        The span over which two elements can plausibly sit within one transcript
        and fold back; also the window used by published genome-wide dsRNA scans.
    ``min_arm_len`` 100 bp
        MDA5 engages long duplexes; an arm much shorter than this cannot form a
        stem the sensor filament can assemble on. A full-length *Alu* is ~300 bp.
    ``max_partners`` 5
        In element-dense regions one *Alu* can pair with dozens of partners.
        Without a cap, a per-sample sum over pairs is dominated by annotation
        density rather than biology.
    """

    max_gap: int = 10_000
    min_arm_len: int = 100
    allow_mixed_family: bool = False
    max_partners: int | None = 5
    # duplex_score weights; must sum to 1.
    w_arm: float = 0.35
    w_gap: float = 0.30
    w_div: float = 0.25
    w_fam: float = 0.10
    arm_ref: int = 300  # full-length Alu
    gap_half: int = 1_000  # gap at which the gap term halves

    def __post_init__(self) -> None:
        if self.max_gap < 0:
            raise ValueError("max_gap must be >= 0")
        if self.min_arm_len < 1:
            raise ValueError("min_arm_len must be >= 1")
        if self.max_partners is not None and self.max_partners < 1:
            raise ValueError("max_partners must be >= 1 or None")
        total = self.w_arm + self.w_gap + self.w_div + self.w_fam
        if not np.isclose(total, 1.0):
            raise ValueError(f"duplex_score weights must sum to 1, got {total}")
        if self.arm_ref < 1 or self.gap_half < 1:
            raise ValueError("arm_ref and gap_half must be >= 1")

    def without_cap(self) -> IrPairParams:
        """Return a copy with no partner cap (used by the equivalence tests)."""
        return replace(self, max_partners=None)


def duplex_score(
    arm_len_min: np.ndarray | float,
    gap_bp: np.ndarray | float,
    mean_divergence: np.ndarray | float,
    same_family: np.ndarray | bool,
    params: IrPairParams | None = None,
) -> np.ndarray:
    """Heuristic duplex-formation potential in ``[0, 1]``.

    Monotone non-decreasing in arm length and family identity, monotone
    non-increasing in gap and divergence. Those four monotonicities are asserted
    by the test suite and are the only properties the score claims.
    """
    p = params or IrPairParams()
    arm = np.asarray(arm_len_min, dtype=np.float64)
    gap = np.asarray(gap_bp, dtype=np.float64)
    div = np.asarray(mean_divergence, dtype=np.float64)
    fam = np.asarray(same_family, dtype=bool)

    f_arm = np.minimum(1.0, arm / float(p.arm_ref))
    f_gap = 1.0 / (1.0 + gap / float(p.gap_half))
    f_div = np.clip(1.0 - div / 100.0, 0.0, 1.0)
    f_fam = np.where(fam, 1.0, 0.5)

    score = p.w_arm * f_arm + p.w_gap * f_gap + p.w_div * f_div + p.w_fam * f_fam
    return np.clip(score, 0.0, 1.0)


def find_ir_pairs(
    te_loci: pd.DataFrame,
    params: IrPairParams | None = None,
    gene_models: GeneModels | None = None,
) -> pd.DataFrame:
    """Enumerate inverted-repeat pairs in a TE locus table.

    Algorithm
    ---------
    Per contig, elements are sorted by ``(start, end)`` with a stable sort. For
    each element *A* the candidate partners *B* form a contiguous slice of the
    sorted array, bounded by two binary searches:

    * ``lo`` — the first element starting at or after ``A.end`` (non-overlapping)
    * ``hi`` — the first element starting after ``A.end + max_gap``

    Because starts are sorted, both bounds move monotonically and each element
    leaves the window permanently, giving ``O(n log n + k)`` for ``k`` emitted
    pairs rather than the ``O(n^2)`` of a naive scan. On GRCh38 there are well
    over a million *Alu* elements, so the distinction is the difference between
    seconds and days.

    Pairs are emitted only when the two members are on **opposite strands**,
    both arms are at least ``min_arm_len``, and (unless
    ``allow_mixed_family``) the families match.

    Elements that physically overlap are never paired: RepeatMasker routinely
    splits one insertion into several records, and two fragments of a single
    element are not an inverted repeat.
    """
    p = params or IrPairParams()
    # Nothing to pair: return the empty table without insisting on columns, since
    # there are no rows whose annotation could be wrong.
    if len(te_loci) == 0:
        return _empty_pair_table()

    cols = ["te_id", "chrom", "start", "end", "strand", "repeat_family", "divergence_pct", "length"]
    missing = [c for c in cols if c not in te_loci.columns]
    if missing:
        raise ValueError(f"te_loci is missing column(s) {missing}")

    frames: list[pd.DataFrame] = []

    for chrom, sub in te_loci.groupby("chrom", sort=True):
        sub = sub.sort_values(["start", "end"], kind="mergesort").reset_index(drop=True)
        n = len(sub)
        if n < 2:
            continue

        starts = sub["start"].to_numpy(dtype=np.int64)
        ends = sub["end"].to_numpy(dtype=np.int64)
        lengths = sub["length"].to_numpy(dtype=np.int64)
        strand = sub["strand"].astype(str).to_numpy()
        family = sub["repeat_family"].astype(str).to_numpy()
        div = sub["divergence_pct"].to_numpy(dtype=np.float64)
        te_ids = sub["te_id"].astype(str).to_numpy()

        long_enough = lengths >= p.min_arm_len

        a_idx_all: list[np.ndarray] = []
        b_idx_all: list[np.ndarray] = []

        for i in range(n - 1):
            if not long_enough[i]:
                continue
            lo = int(np.searchsorted(starts, ends[i], side="left"))
            if lo <= i:
                lo = i + 1
            hi = int(np.searchsorted(starts, ends[i] + p.max_gap, side="right"))
            if hi <= lo:
                continue
            j = np.arange(lo, hi, dtype=np.int64)
            keep = long_enough[j] & (strand[j] != strand[i])
            if not p.allow_mixed_family:
                keep &= family[j] == family[i]
            if not keep.any():
                continue
            j = j[keep]
            a_idx_all.append(np.full(j.size, i, dtype=np.int64))
            b_idx_all.append(j)

        if not a_idx_all:
            continue

        ai = np.concatenate(a_idx_all)
        bi = np.concatenate(b_idx_all)

        gap = starts[bi] - ends[ai]
        arm_min = np.minimum(lengths[ai], lengths[bi])
        same_fam = family[ai] == family[bi]
        mean_div = 0.5 * (div[ai] + div[bi])
        score = duplex_score(arm_min, gap, mean_div, same_fam, p)

        block = pd.DataFrame(
            {
                "te_id_a": te_ids[ai],
                "te_id_b": te_ids[bi],
                "chrom": str(chrom),
                "gap_bp": gap.astype(np.int64),
                "arm_len_min": arm_min.astype(np.int64),
                "same_family": same_fam,
                "family": np.where(same_fam, family[ai], "mixed"),
                "duplex_score": score,
            }
        )
        frames.append(block)

    if not frames:
        return _empty_pair_table()

    pairs = pd.concat(frames, ignore_index=True)
    pairs["pair_id"] = pairs["te_id_a"] + "~" + pairs["te_id_b"]

    if p.max_partners is not None:
        pairs = _cap_partners(pairs, p.max_partners)

    pairs = assign_transcript_context(pairs, te_loci, gene_models)

    pairs = pairs.sort_values(["chrom", "pair_id"], kind="mergesort").reset_index(drop=True)
    pairs["transcript_context"] = pd.Categorical(
        pairs["transcript_context"],
        categories=["shared_3utr", "shared_intron", "shared_transcript", "intergenic"],
    )
    pairs = pairs[list(IR_PAIR_TABLE.column_names)]
    return IR_PAIR_TABLE.validate(pairs)


def _empty_pair_table() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in IR_PAIR_TABLE.column_names})
    df = df.astype(
        {
            "gap_bp": "int64",
            "arm_len_min": "int64",
            "same_family": "bool",
            "duplex_score": "float64",
        }
    )
    df["transcript_context"] = pd.Categorical(
        df["transcript_context"],
        categories=["shared_3utr", "shared_intron", "shared_transcript", "intergenic"],
    )
    return df


def _cap_partners(pairs: pd.DataFrame, k: int) -> pd.DataFrame:
    """Bound every element to at most ``k`` partners by greedy b-matching.

    Pairs are considered in descending ``duplex_score`` and a pair is accepted
    only while **both** of its members still have unused quota. This is the
    standard greedy approximation to a degree-constrained subgraph, and unlike
    a "top-k of either member" rule it actually delivers the guarantee the
    parameter advertises: no element can appear in more than ``k`` pairs.

    Why the guarantee matters: in *Alu*-dense regions a single element can have
    dozens of opposite-strand neighbours. Under a union rule a hub element
    retains all of them, because each spoke's only partner is the hub, and a
    per-sample sum over pairs then measures annotation density rather than
    biology. Greedy b-matching spends the hub's quota on its best-scoring
    partners instead.

    The cost is that a sparse element whose only partner is a saturated hub
    loses its pair. That is the intended behaviour: such a pair is precisely the
    ambiguous one.

    Ties are broken by ``pair_id`` so the result never depends on row order.
    """
    if pairs.empty:
        return pairs

    ordered = pairs.sort_values(
        ["duplex_score", "pair_id"], ascending=[False, True], kind="mergesort"
    )
    used: dict[str, int] = {}
    keep_positions: list[int] = []
    a_vals = ordered["te_id_a"].astype(str).to_numpy()
    b_vals = ordered["te_id_b"].astype(str).to_numpy()
    index_vals = ordered.index.to_numpy()

    for pos in range(len(ordered)):
        a = a_vals[pos]
        b = b_vals[pos]
        if used.get(a, 0) >= k or used.get(b, 0) >= k:
            continue
        used[a] = used.get(a, 0) + 1
        used[b] = used.get(b, 0) + 1
        keep_positions.append(index_vals[pos])

    return pairs.loc[keep_positions].sort_index().copy()


def assign_transcript_context(
    pairs: pd.DataFrame,
    te_loci: pd.DataFrame,
    gene_models: GeneModels | None,
) -> pd.DataFrame:
    """Classify each pair by the transcript it shares, if any.

    A pair is only capable of forming an *intramolecular* duplex when both
    members are transcribed into the same RNA. Classification is therefore by the
    most specific shared context:

    ``shared_3utr``
        both members inside the 3' UTR of one transcript — the configuration
        reported for the IR-*Alu*s that retain transcripts in the nucleus and
        that dominate drug-induced immunogenic dsRNA
    ``shared_intron``
        both members inside the intronic span of one transcript
    ``shared_transcript``
        both members within one transcript's span but not both in a single
        intron or 3' UTR
    ``intergenic``
        no transcript contains both

    Two asymmetries are worth knowing about, because they point in opposite
    directions:

    * ``shared_3utr`` is computed loosely first and then refined, so the reported
      class is exact: both members must lie in the 3' UTR of **one** transcript
      (see :func:`_refine_shared_3utr`).
    * ``shared_intron`` is **conservative**. It requires that neither member
      touches *any* annotated exon, not merely none of the containing
      transcript's. A pair that is intronic in its host but overlaps an exon of
      some other, overlapping transcript is therefore reported as
      ``shared_transcript``. The count is an under-estimate, never an
      over-estimate.

    ``host_gene_id`` is the gene of the first containing transcript in coordinate
    order, or, for a refined ``shared_3utr`` pair, the gene of the transcript
    whose UTR holds both members. Where several transcripts qualify, one is
    chosen deterministically; the column names a host, it does not enumerate
    them.

    Without gene models every pair is ``intergenic`` and ``host_gene_id`` is
    null; the column is still emitted so the schema does not change shape
    depending on what the caller supplied.
    """
    out = pairs.copy()
    if out.empty:
        out["transcript_context"] = pd.Series(dtype="object")
        out["host_gene_id"] = pd.Series(dtype="object")
        return out

    if gene_models is None or gene_models.transcripts.empty:
        out["transcript_context"] = "intergenic"
        out["host_gene_id"] = None
        return out

    pos = te_loci.set_index("te_id")[["start", "end"]]
    a = pos.reindex(out["te_id_a"].to_numpy())
    b = pos.reindex(out["te_id_b"].to_numpy())
    lo = np.minimum(a["start"].to_numpy(), b["start"].to_numpy())
    hi = np.maximum(a["end"].to_numpy(), b["end"].to_numpy())

    tx_index = IntervalIndex(gene_models.transcripts)
    utr_index = IntervalIndex(gene_models.three_utr) if not gene_models.three_utr.empty else None
    exon_index = IntervalIndex(gene_models.exons) if not gene_models.exons.empty else None

    # Per-contig gene_id arrays, pulled out of pandas once. Indexing a DataFrame
    # inside the loop below would dominate the runtime at genome scale.
    gene_ids_by_chrom: dict[str, np.ndarray] = {}
    for chrom_key in tx_index.contigs():
        payload = tx_index.payload(chrom_key)
        gene_ids_by_chrom[chrom_key] = (
            payload["gene_id"].astype(str).to_numpy()
            if "gene_id" in payload.columns
            else np.full(len(payload), "", dtype=object)
        )

    n = len(out)
    contexts = np.empty(n, dtype=object)
    hosts = np.empty(n, dtype=object)

    chrom_arr = out["chrom"].astype(str).to_numpy()
    a_start = a["start"].to_numpy(dtype=np.int64)
    a_end = a["end"].to_numpy(dtype=np.int64)
    b_start = b["start"].to_numpy(dtype=np.int64)
    b_end = b["end"].to_numpy(dtype=np.int64)
    lo_arr = np.asarray(lo, dtype=np.int64)
    hi_arr = np.asarray(hi, dtype=np.int64)

    for k in range(n):
        chrom = chrom_arr[k]
        arrays = tx_index.arrays(chrom)
        ctx = "intergenic"
        host: str | None = None

        if arrays is not None:
            starts, ends, max_end = arrays
            span_lo = int(lo_arr[k])
            span_hi = int(hi_arr[k])
            # Transcripts that start at or before the pair span and end at or
            # after it are the only ones that can transcribe both members.
            upper = int(np.searchsorted(starts, span_lo, side="right"))
            if upper > 0:
                cand = np.nonzero(ends[:upper] >= span_hi)[0]
                if cand.size:
                    host = str(gene_ids_by_chrom[chrom][cand[0]])
                    ctx = "shared_transcript"
                    a_iv = (int(a_start[k]), int(a_end[k]))
                    b_iv = (int(b_start[k]), int(b_end[k]))
                    if (
                        utr_index is not None
                        and utr_index.covered_fully(chrom, *a_iv)
                        and utr_index.covered_fully(chrom, *b_iv)
                    ):
                        ctx = "shared_3utr"
                    elif (
                        exon_index is not None
                        and not exon_index.touches(chrom, *a_iv)
                        and not exon_index.touches(chrom, *b_iv)
                    ):
                        ctx = "shared_intron"

        contexts[k] = ctx
        hosts[k] = host

    out["transcript_context"] = contexts
    out["host_gene_id"] = hosts

    if utr_index is not None:
        out = _refine_shared_3utr(out, gene_models, a_start, a_end, b_start, b_end)
    return out


def _refine_shared_3utr(
    pairs: pd.DataFrame,
    gene_models: GeneModels,
    a_start: np.ndarray,
    a_end: np.ndarray,
    b_start: np.ndarray,
    b_end: np.ndarray,
) -> pd.DataFrame:
    """Demand that both members lie in the 3' UTR of *one* transcript.

    The sweep above tests each member against the union of every transcript's 3'
    UTR blocks, which is fast but too permissive: two elements can each sit in a
    different overlapping gene's UTR and still pass. Only a pair inside one
    transcript's UTR can fold back within one RNA molecule, so the loose result
    is a strict superset of the correct one and is refined here.

    Refining rather than replacing keeps the genome-scale cost down: the loose
    pass narrows ~1.8 million pairs to a few thousand candidates, and only those
    pay for the exact per-transcript test.

    A pair that fails is demoted to ``shared_intron`` where neither member
    touches an exon, and to ``shared_transcript`` otherwise.
    """
    mask = (pairs["transcript_context"] == "shared_3utr").to_numpy()
    if not mask.any():
        return pairs

    utr = gene_models.three_utr
    by_tx: dict[str, list[tuple[int, int]]] = {}
    for tx_id, chrom, start, end in zip(
        utr["transcript_id"].astype(str),
        utr["chrom"].astype(str),
        utr["start"].to_numpy(dtype=np.int64),
        utr["end"].to_numpy(dtype=np.int64),
        strict=True,
    ):
        by_tx.setdefault(f"{chrom}\t{tx_id}", []).append((int(start), int(end)))
    for key in by_tx:
        by_tx[key].sort()

    tx_gene = dict(
        zip(
            gene_models.transcripts["transcript_id"].astype(str),
            gene_models.transcripts["gene_id"].astype(str),
            strict=True,
        )
    )
    utr_index = IntervalIndex(utr, payload_cols=["transcript_id"])
    exon_index = IntervalIndex(gene_models.exons) if not gene_models.exons.empty else None

    chrom_arr = pairs["chrom"].astype(str).to_numpy()
    contexts = pairs["transcript_context"].astype(str).to_numpy().copy()
    hosts = pairs["host_gene_id"].to_numpy().copy()

    def covering_transcripts(chrom: str, start: int, end: int) -> set[str]:
        """Transcripts whose own 3' UTR blocks fully cover ``[start, end)``."""
        hit = utr_index.overlapping(chrom, start, end)
        if hit.size == 0:
            return set()
        names = utr_index.payload(chrom).iloc[hit]["transcript_id"].astype(str).unique()
        found: set[str] = set()
        for tx_id in names:
            blocks = by_tx.get(f"{chrom}\t{tx_id}")
            if not blocks:
                continue
            cursor = start
            for b_s, b_e in blocks:
                if b_s > cursor:
                    break
                cursor = max(cursor, b_e)
                if cursor >= end:
                    break
            if cursor >= end:
                found.add(tx_id)
        return found

    n_demoted = 0
    for k in np.nonzero(mask)[0]:
        chrom = chrom_arr[k]
        shared = covering_transcripts(chrom, int(a_start[k]), int(a_end[k])) & covering_transcripts(
            chrom, int(b_start[k]), int(b_end[k])
        )
        if shared:
            tx_id = sorted(shared)[0]
            hosts[k] = tx_gene.get(tx_id, hosts[k])
            continue
        n_demoted += 1
        if (
            exon_index is not None
            and not exon_index.touches(chrom, int(a_start[k]), int(a_end[k]))
            and not exon_index.touches(chrom, int(b_start[k]), int(b_end[k]))
        ):
            contexts[k] = "shared_intron"
        else:
            contexts[k] = "shared_transcript"

    pairs = pairs.copy()
    pairs["transcript_context"] = contexts
    pairs["host_gene_id"] = hosts
    pairs.attrs["n_3utr_demoted"] = n_demoted
    return pairs


def _brute_force_pairs(te_loci: pd.DataFrame, params: IrPairParams) -> set[tuple[str, str]]:
    """Reference ``O(n^2)`` implementation, used only by the test suite.

    Kept in the package rather than the tests so that it is version-locked to the
    production implementation it checks.
    """
    out: set[tuple[str, str]] = set()
    for _chrom, sub in te_loci.groupby("chrom", sort=True):
        rows = sub.sort_values(["start", "end"], kind="mergesort").reset_index(drop=True)
        recs = rows.to_dict("records")
        for i in range(len(recs)):
            for j in range(len(recs)):
                if i == j:
                    continue
                x, y = recs[i], recs[j]
                if (x["start"], x["end"]) > (y["start"], y["end"]):
                    continue
                if y["start"] < x["end"]:  # overlapping
                    continue
                if y["start"] - x["end"] > params.max_gap:
                    continue
                if str(x["strand"]) == str(y["strand"]):
                    continue
                if min(x["length"], y["length"]) < params.min_arm_len:
                    continue
                if not params.allow_mixed_family and x["repeat_family"] != y["repeat_family"]:
                    continue
                out.add((str(x["te_id"]), str(y["te_id"])))
    return out
