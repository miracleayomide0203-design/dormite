"""Per-sample scores: dormancy, immunogenic TE load, and ADAR1 buffering.

All scores are **rank-based within sample**. A rank score is invariant to library
size and to any monotone normalisation, which matters more for repeat features
than for genes: TE quantification is unusually sensitive to sequencing depth,
because the number of multi-mapping reads available for reassignment scales with
depth. A score built on ranks cannot be driven by that.

Every score is returned with the number of features that contributed, and
:func:`permutation_pvalue` provides the matched-random null. A score without its
null is not interpretable — in a 20,000-feature table, a mean rank over 40
arbitrary features is rarely near 0.5.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .annotation import IntervalIndex
from .schemas import SCORE_TABLE

__all__ = [
    "ARREST_MARKERS",
    "LONG_COLUMNS",
    "DSRNA_SENSORS",
    "INTERFERON_STIMULATED",
    "PROLIFERATION_MARKERS",
    "RNA_EDITING_DECAY",
    "adar_buffer_score",
    "crosswalk_by_overlap",
    "dormancy_score",
    "ir_dsrna_load",
    "ir_pair_member_ids",
    "permutation_pvalue",
    "rank_score",
    "signature_score",
]

# ---------------------------------------------------------------------------
# Built-in marker sets.
#
# PROVENANCE, stated plainly: these are curated canonical markers assembled from
# textbook cell-cycle and innate-immune biology, chosen so that every member is
# individually defensible. They are NOT a reproduction of any published
# multi-gene classifier, and in particular they are NOT the 139-gene G0-arrest
# signature of the published quiescence work. For publication-grade dormancy
# scoring, supply that signature explicitly via ``signature_score`` or the CLI's
# ``--signatures`` option; these defaults exist so the pipeline is runnable and
# testable out of the box, not so that it can skip the real signature.
# ---------------------------------------------------------------------------

PROLIFERATION_MARKERS: tuple[str, ...] = (
    "MKI67",
    "PCNA",
    "TOP2A",
    "CCNB1",
    "CCNA2",
    "CDK1",
    "BUB1",
    "BUB1B",
    "AURKA",
    "AURKB",
    "PLK1",
    "TYMS",
    "RRM2",
    "TK1",
    "MCM2",
    "MCM3",
    "MCM4",
    "MCM5",
    "MCM6",
    "MCM7",
    "E2F1",
    "FOXM1",
    "CENPF",
    "UBE2C",
    "BIRC5",
    "CDC20",
    "KIF11",
    "NUSAP1",
    "ASPM",
    "TPX2",
)
"""Genes high in actively cycling cells. Down in G0 arrest."""

ARREST_MARKERS: tuple[str, ...] = (
    "CDKN1A",
    "CDKN1B",
    "CDKN2A",
    "CDKN2B",
    "RB1",
    "FOXO3",
    "THBS1",
    "NR2F1",
    "SOX9",
    "TGFB2",
    "BMP7",
    "GAS1",
    "GAS6",
    "CEBPD",
    "DDIT4",
    "TXNIP",
    "KLF4",
    "ZFP36",
    "BTG1",
    "BTG2",
    "MXI1",
    "PER1",
)
"""Genes associated with reversible arrest.

``NR2F1`` is included deliberately: it is the marker that stratifies dormant
disseminated tumour cells in breast cancer patients, and so is the single most
directly relevant gene in this set to the disseminated-tumour-cell question.
"""

DSRNA_SENSORS: tuple[str, ...] = (
    "IFIH1",
    "DDX58",
    "MAVS",
    "EIF2AK2",
    "OAS1",
    "OAS2",
    "OAS3",
    "OASL",
)
"""Cytosolic double-stranded RNA sensors. ``IFIH1`` encodes MDA5."""

RNA_EDITING_DECAY: tuple[str, ...] = ("ADAR", "ADARB1", "XRN1", "DHX9", "STAU1")
"""Machinery that edits or degrades endogenous duplex RNA before it is sensed."""

INTERFERON_STIMULATED: tuple[str, ...] = (
    "ISG15",
    "IFI6",
    "IFI27",
    "IFI44",
    "IFI44L",
    "IFIT1",
    "IFIT2",
    "IFIT3",
    "MX1",
    "MX2",
    "OAS1",
    "OASL",
    "RSAD2",
    "STAT1",
    "STAT2",
    "IRF7",
    "IRF9",
    "BST2",
    "XAF1",
    "USP18",
    "HERC5",
    "CMPK2",
    "EPSTI1",
    "SAMD9L",
)
"""Type I interferon response genes — the readout of a viral-mimicry state."""


@dataclass
class ScoreResult:
    """A per-sample score with its provenance."""

    name: str
    values: pd.Series
    n_features_used: int
    n_features_requested: int
    method: str
    missing: tuple[str, ...] = ()

    def to_table(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "sample_id": self.values.index.astype(str),
                "score_name": self.name,
                "value": self.values.to_numpy(dtype=np.float64),
                "n_features_used": int(self.n_features_used),
                "method": self.method,
            }
        )
        out = df.reset_index(drop=True)
        out.attrs["missing_features"] = self.missing
        out.attrs["n_features_requested"] = self.n_features_requested
        return SCORE_TABLE.validate(out)


LONG_COLUMNS = frozenset({"feature_id", "feature_type", "sample_id", "count"})


def _as_matrix(data: pd.DataFrame, feature_type: str | None) -> pd.DataFrame:
    """Accept either a canonical long count table or a wide expression matrix.

    The rank-based scores need only an ordering of features within each sample,
    so they work on any monotone measure of expression. That matters in
    practice: most public cohorts distribute normalised values (log2 FPKM, TPM,
    microarray intensities) rather than raw counts, and requiring counts would
    make the scoring modules unusable on exactly the clinical datasets that
    carry survival data.

    A wide matrix is features (index) by samples (columns) and may hold any
    continuous values, negatives included. ``feature_type`` is ignored for a
    wide matrix, which carries no type column.
    """
    if LONG_COLUMNS.issubset(data.columns):
        sub = data if feature_type is None else data[data["feature_type"] == feature_type]
        if sub.empty:
            return pd.DataFrame()
        wide = sub.pivot_table(
            index="feature_id", columns="sample_id", values="count", aggfunc="sum", fill_value=0
        )
        wide.columns.name = None
        return wide

    if data.empty:
        return pd.DataFrame()
    if not all(pd.api.types.is_numeric_dtype(data[c]) for c in data.columns):
        bad = [c for c in data.columns if not pd.api.types.is_numeric_dtype(data[c])][:5]
        raise ValueError(
            f"expected a long count table with columns {sorted(LONG_COLUMNS)}, or a wide "
            f"features-by-samples matrix of numbers; column(s) {bad} are not numeric"
        )
    return data


def _wide_for(counts: pd.DataFrame, feature_type: str | None) -> pd.DataFrame:
    return _as_matrix(counts, feature_type)


def rank_score(
    counts: pd.DataFrame,
    features: Sequence[str],
    *,
    feature_type: str | None = None,
    name: str = "rank_score",
) -> ScoreResult:
    """Mean within-sample percentile rank of ``features``.

    Ranks are computed over **every** feature present in the table for that
    sample, then averaged across the requested features and scaled to ``[0, 1]``.
    A value of 0.5 is what an arbitrary feature set would give.

    Ties take the average rank, so a block of zero-count features does not
    receive an arbitrary ordering.
    """
    wide = _wide_for(counts, feature_type)
    if wide.empty:
        if LONG_COLUMNS.issubset(counts.columns):
            raise ValueError(
                f"no features of type {feature_type!r} in the count table; "
                f"present types are {sorted(set(counts['feature_type'].astype(str)))}"
            )
        raise ValueError("the expression matrix is empty")

    wanted = list(dict.fromkeys(str(f) for f in features))
    present = [f for f in wanted if f in wide.index]
    missing = tuple(f for f in wanted if f not in wide.index)
    if not present:
        raise ValueError(
            f"none of the {len(wanted)} requested features are in the count table "
            f"(first few requested: {wanted[:5]})"
        )

    ranks = wide.rank(axis=0, method="average", pct=True)
    values = ranks.loc[present].mean(axis=0)

    return ScoreResult(
        name=name,
        values=values,
        n_features_used=len(present),
        n_features_requested=len(wanted),
        method=f"mean percentile rank over {len(present)} features",
        missing=missing,
    )


def signature_score(
    counts: pd.DataFrame,
    up: Sequence[str],
    down: Sequence[str] = (),
    *,
    feature_type: str | None = "gene",
    name: str = "signature",
) -> ScoreResult:
    """Two-sided signature score: ``mean rank(up) - mean rank(down)``.

    Range is ``[-1, 1]``; zero means the two blocks sit at the same average rank.
    The subtraction is what makes the score robust to a global shift in library
    composition: a sample with broadly compressed counts moves both blocks
    together and the difference is unchanged.
    """
    up_res = rank_score(counts, up, feature_type=feature_type, name=f"{name}_up")
    if not len(down):
        return ScoreResult(
            name=name,
            values=up_res.values,
            n_features_used=up_res.n_features_used,
            n_features_requested=up_res.n_features_requested,
            method="mean percentile rank (one-sided signature)",
            missing=up_res.missing,
        )
    down_res = rank_score(counts, down, feature_type=feature_type, name=f"{name}_down")
    values = up_res.values - down_res.values.reindex(up_res.values.index)
    return ScoreResult(
        name=name,
        values=values,
        n_features_used=up_res.n_features_used + down_res.n_features_used,
        n_features_requested=up_res.n_features_requested + down_res.n_features_requested,
        method="mean rank(up) minus mean rank(down)",
        missing=up_res.missing + down_res.missing,
    )


def dormancy_score(
    counts: pd.DataFrame,
    *,
    arrest: Sequence[str] = ARREST_MARKERS,
    proliferation: Sequence[str] = PROLIFERATION_MARKERS,
    feature_type: str | None = "gene",
) -> ScoreResult:
    """Score G0 arrest: high means arrested, low means cycling.

    Defined as ``mean rank(arrest markers) - mean rank(proliferation markers)``.
    See the module header for the provenance of the default marker sets and why
    a published signature should be supplied for real work.
    """
    res = signature_score(
        counts, up=arrest, down=proliferation, feature_type=feature_type, name="dormancy_score"
    )
    return ScoreResult(
        name="dormancy_score",
        values=res.values,
        n_features_used=res.n_features_used,
        n_features_requested=res.n_features_requested,
        method="rank(arrest) - rank(proliferation)",
        missing=res.missing,
    )


def adar_buffer_score(
    counts: pd.DataFrame,
    *,
    editors: Sequence[str] = RNA_EDITING_DECAY,
    sensors: Sequence[str] = DSRNA_SENSORS,
    feature_type: str | None = "gene",
) -> ScoreResult:
    """Capacity to defuse endogenous duplex RNA before it is sensed.

    High values mean editing and decay machinery dominates the sensors, so an
    IR-dsRNA burden can be tolerated without an interferon response. Low values
    mean the same burden is more likely to be converted into viral mimicry. This
    is the axis that decides whether a high ``ir_dsrna_load`` has any
    immunological consequence, which is why the two are interpreted together and
    never separately.
    """
    res = signature_score(
        counts, up=editors, down=sensors, feature_type=feature_type, name="adar_buffer"
    )
    return ScoreResult(
        name="adar_buffer",
        values=res.values,
        n_features_used=res.n_features_used,
        n_features_requested=res.n_features_requested,
        method="rank(editing/decay) - rank(dsRNA sensors)",
        missing=res.missing,
    )


def ir_pair_member_ids(ir_pairs: pd.DataFrame) -> dict[str, float]:
    """Map each TE locus in an IR pair to its best ``duplex_score``.

    A locus can belong to several pairs; the maximum is taken because the
    relevant quantity is whether the locus can form *a* duplex, not how many
    partners the annotation happens to give it.
    """
    if ir_pairs.empty:
        return {}
    long = pd.concat(
        [
            ir_pairs[["te_id_a", "duplex_score"]].rename(columns={"te_id_a": "te_id"}),
            ir_pairs[["te_id_b", "duplex_score"]].rename(columns={"te_id_b": "te_id"}),
        ],
        ignore_index=True,
    )
    best = long.groupby("te_id", observed=True)["duplex_score"].max()
    return {str(k): float(v) for k, v in best.items()}


def ir_dsrna_load(
    counts: pd.DataFrame,
    ir_pairs: pd.DataFrame,
    *,
    id_map: dict[str, str] | None = None,
    weighted: bool = True,
) -> ScoreResult:
    """Fraction of TE expression attributable to inverted-repeat loci.

    .. math::

        \\mathrm{load} = \\frac{\\sum_{i \\in \\mathrm{IR}} w_i c_i}
                              {\\sum_{j} c_j}

    where :math:`c` are TE-locus counts and :math:`w` is ``duplex_score``
    (or 1 when ``weighted=False``).

    **A fraction, deliberately.** Reporting the numerator alone would make the
    score a restatement of total TE output, and total TE output is already known
    to rise in cancer. The question this package asks is whether the *immunogenic
    composition* of the TE programme shifts, which only a ratio can answer. A
    sample can double its TE expression with no change in load, or hold TE
    expression constant while load doubles; those are different biology and must
    not collapse to one number.

    Parameters
    ----------
    id_map
        Mapping from count-table ``feature_id`` to annotation ``te_id``, for the
        usual case where the quantifier's locus names differ from the
        annotation's. Build one with :func:`crosswalk_by_overlap`. Without it the
        identifiers must already agree, and if none overlap the function raises
        rather than silently returning zero.
    """
    te = counts[counts["feature_type"] == "te_locus"]
    if te.empty:
        raise ValueError("count table contains no te_locus features")

    weights = ir_pair_member_ids(ir_pairs)
    if not weights:
        raise ValueError("ir_pairs is empty; nothing to score")

    feature_ids = te["feature_id"].astype(str)
    mapped = feature_ids.map(id_map) if id_map is not None else feature_ids

    w = mapped.map(weights)
    n_matched = int(w.notna().sum())
    if n_matched == 0:
        example_counts = list(feature_ids.unique()[:3])
        example_ann = list(weights)[:3]
        raise ValueError(
            "no count-table locus identifiers matched the IR-pair annotation. "
            f"Count table uses e.g. {example_counts}; annotation uses e.g. "
            f"{example_ann}. Supply id_map (see crosswalk_by_overlap)."
        )

    if not weighted:
        w = w.notna().astype(float).where(w.notna())

    frame = te.assign(_w=w.to_numpy())
    total = frame.groupby("sample_id", observed=True)["count"].sum()
    numer = (
        frame.assign(_wc=frame["_w"].fillna(0.0) * frame["count"])
        .groupby("sample_id", observed=True)["_wc"]
        .sum()
    )
    if (total == 0).any():
        bad = list(total[total == 0].index)
        raise ValueError(f"sample(s) {bad} have zero total TE counts")

    values = (numer / total).astype(float)
    return ScoreResult(
        name="ir_dsrna_load",
        values=values,
        n_features_used=n_matched,
        n_features_requested=int(feature_ids.nunique()),
        method=(
            "duplex-weighted IR-locus counts / total TE counts"
            if weighted
            else "IR-locus counts / total TE counts"
        ),
    )


def crosswalk_by_overlap(
    quant_loci: pd.DataFrame,
    te_loci: pd.DataFrame,
    *,
    min_reciprocal_frac: float = 0.5,
) -> dict[str, str]:
    """Map a quantifier's locus coordinates onto annotation ``te_id``s.

    Quantifiers name loci with their own conventions — Telescope uses cytoband
    strings such as ``L1FLnI_10p11.22u``, SQuIRE uses coordinates, MAJEC uses the
    RepeatMasker record. Joining expression to an independently built annotation
    therefore requires the coordinates the quantifier actually used, which come
    from its annotation file, not from the count matrix. There is no way around
    that, and guessing a mapping from identifier text would be worse than
    failing.

    ``quant_loci`` must carry ``feature_id, chrom, start, end``. A mapping is
    emitted only where reciprocal overlap reaches ``min_reciprocal_frac``, so a
    short element inside a long one is not treated as the same feature.
    """
    required = {"feature_id", "chrom", "start", "end"}
    missing = required - set(quant_loci.columns)
    if missing:
        raise ValueError(f"quant_loci missing column(s) {sorted(missing)}")
    if te_loci.empty or quant_loci.empty:
        return {}

    index = IntervalIndex(te_loci, payload_cols=["te_id", "start", "end"])
    out: dict[str, str] = {}

    for fid, chrom, start, end in zip(
        quant_loci["feature_id"].astype(str),
        quant_loci["chrom"].astype(str),
        quant_loci["start"].to_numpy(dtype=np.int64),
        quant_loci["end"].to_numpy(dtype=np.int64),
        strict=True,
    ):
        hits = index.overlapping(chrom, int(start), int(end))
        if hits.size == 0:
            continue
        payload = index.payload(chrom).iloc[hits]
        q_len = max(int(end - start), 1)
        best_id, best_score = None, 0.0
        for te_id, t_start, t_end in zip(
            payload["te_id"].astype(str),
            payload["start"].to_numpy(dtype=np.int64),
            payload["end"].to_numpy(dtype=np.int64),
            strict=True,
        ):
            ov = max(0, min(int(end), int(t_end)) - max(int(start), int(t_start)))
            t_len = max(int(t_end - t_start), 1)
            recip = min(ov / q_len, ov / t_len)
            if recip > best_score:
                best_id, best_score = te_id, recip
        if best_id is not None and best_score >= min_reciprocal_frac:
            out[fid] = best_id
    return out


def permutation_pvalue(
    counts: pd.DataFrame,
    features: Sequence[str],
    *,
    feature_type: str | None = "gene",
    n_permutations: int = 1_000,
    seed: int = 0,
    match_expression: bool = True,
) -> pd.DataFrame:
    """Empirical null for a rank score, by resampling matched feature sets.

    Random feature sets are drawn with the same size as ``features``. With
    ``match_expression`` the draw is stratified by decile of mean expression, so
    the null reflects a set of comparably expressed features rather than the
    transcriptome at large — without that matching, any signature of
    highly-expressed genes looks significant.

    Returns one row per sample with the observed score, the null mean and
    standard deviation, and a two-sided empirical p-value with the standard
    ``(r + 1) / (n + 1)`` correction, which keeps the p-value from ever being
    exactly zero.
    """
    wide = _wide_for(counts, feature_type)
    if wide.empty:
        raise ValueError(f"no features of type {feature_type!r} in the count table")

    present = [f for f in dict.fromkeys(str(f) for f in features) if f in wide.index]
    if not present:
        raise ValueError("none of the requested features are present")

    ranks = wide.rank(axis=0, method="average", pct=True)
    observed = ranks.loc[present].mean(axis=0)

    rng = np.random.default_rng(seed)
    all_features = np.asarray(wide.index)
    k = len(present)

    if match_expression:
        mean_expr = wide.mean(axis=1)
        strata = pd.qcut(mean_expr.rank(method="first"), 10, labels=False)
        target = pd.Series(strata, index=wide.index).loc[present].value_counts()
        pools = {s: np.asarray(wide.index[strata == s]) for s in target.index}
    else:
        target, pools = None, None

    null = np.empty((n_permutations, wide.shape[1]), dtype=np.float64)
    for b in range(n_permutations):
        if target is not None and pools is not None:
            picks: list[str] = []
            for s, need in target.items():
                pool = pools[s]
                take = min(int(need), pool.size)
                if take:
                    picks.extend(rng.choice(pool, size=take, replace=False).tolist())
            draw = picks or rng.choice(all_features, size=k, replace=False).tolist()
        else:
            draw = rng.choice(all_features, size=k, replace=False).tolist()
        null[b] = ranks.loc[draw].mean(axis=0).to_numpy()

    centre = null.mean(axis=0)
    obs = observed.to_numpy()
    more_extreme = (np.abs(null - centre) >= np.abs(obs - centre)).sum(axis=0)

    return pd.DataFrame(
        {
            "sample_id": wide.columns.astype(str),
            "observed": obs,
            "null_mean": centre,
            "null_sd": null.std(axis=0, ddof=1),
            "p_empirical": (more_extreme + 1) / (n_permutations + 1),
            "n_features": k,
            "n_permutations": n_permutations,
        }
    ).reset_index(drop=True)


def combine_scores(results: Iterable[ScoreResult]) -> pd.DataFrame:
    """Stack several :class:`ScoreResult` objects into one score table."""
    frames = [r.to_table() for r in results]
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in SCORE_TABLE.column_names})
    return pd.concat(frames, ignore_index=True)
