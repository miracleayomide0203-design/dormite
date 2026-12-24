"""Differential expression over a joint gene and TE feature space.

Scope, stated honestly
----------------------
This is a compact negative-binomial GLM with median-of-ratios normalisation,
trended dispersion shrinkage and a Wald test. It exists so that the pipeline is
self-contained and end-to-end testable, and because the **joint** gene+TE feature
space needs normalisation decided once across both feature classes rather than
twice.

It is **not** a replacement for DESeq2 or edgeR, and the documentation says so
wherever it is mentioned. For a manuscript, export the count matrix with
:func:`export_for_deseq2` and run the established tool. The value added here is
the feature-space handling and the exon-overlap partitioning, not the GLM.

Why normalisation must span genes and TEs together
--------------------------------------------------
Size factors computed on TE features alone are estimated from a set whose total
is itself the quantity under study: if a condition genuinely raises global TE
output, TE-only normalisation divides that signal straight back out. Genes
provide the stable reference. This is the single most consequential choice in a
TE differential-expression analysis and the easiest one to get wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .quant import to_wide

__all__ = [
    "DeResult",
    "benjamini_hochberg",
    "differential_expression",
    "estimate_dispersions",
    "export_for_deseq2",
    "median_of_ratios_size_factors",
]


def median_of_ratios_size_factors(
    wide: pd.DataFrame, *, reference_features: pd.Index | None = None
) -> pd.Series:
    """Median-of-ratios size factors.

    Each sample's factor is the median across features of its count divided by
    the geometric mean of that feature across samples. Features with a zero in
    any sample are excluded from the geometric mean, as they carry no ratio
    information.

    Parameters
    ----------
    reference_features
        Restrict the estimate to these features — normally the genes, so that
        global TE output cannot normalise itself away. See the module docstring.
    """
    mat = (
        wide
        if reference_features is None
        else wide.loc[wide.index.intersection(reference_features)]
    )
    values = mat.to_numpy(dtype=np.float64)
    if values.size == 0:
        raise ValueError("no features available for size-factor estimation")

    with np.errstate(divide="ignore"):
        log_counts = np.log(values)
    usable = np.all(np.isfinite(log_counts), axis=1)
    if usable.sum() < 10:
        raise ValueError(
            f"only {int(usable.sum())} feature(s) are non-zero in every sample; "
            "median-of-ratios normalisation needs more. Filter less aggressively, "
            "or pass reference_features covering the genes."
        )
    log_gm = log_counts[usable].mean(axis=1, keepdims=True)
    ratios = np.exp(log_counts[usable] - log_gm)
    factors = np.median(ratios, axis=0)
    # Centre so the factors multiply to one; this keeps fitted means on the
    # original count scale rather than silently rescaling every result.
    factors = factors / np.exp(np.mean(np.log(factors)))
    return pd.Series(factors, index=wide.columns, name="size_factor")


def estimate_dispersions(
    wide: pd.DataFrame,
    size_factors: pd.Series,
    *,
    design: np.ndarray | None = None,
    shrink: float = 0.5,
) -> pd.DataFrame:
    """Per-feature negative-binomial dispersion with a fitted trend.

    Three steps, in the order DESeq2 established:

    1. A method-of-moments estimate per feature from the normalised counts.
    2. A parametric trend ``alpha(mu) = a / mu + b`` fitted across features.
    3. Shrinkage of each feature's estimate toward the trend in log space.

    Shrinkage is what makes a 10-sample experiment usable: an unshrunk
    feature-wise dispersion from a handful of replicates is so noisy that the
    Wald test built on it is anti-conservative for exactly the low-count features
    that dominate a TE locus table.
    """
    if not 0.0 <= shrink <= 1.0:
        raise ValueError("shrink must be between 0 and 1")

    counts = wide.to_numpy(dtype=np.float64)
    sf = size_factors.reindex(wide.columns).to_numpy(dtype=np.float64)
    norm = counts / sf[None, :]

    mu = norm.mean(axis=1)
    var = norm.var(axis=1, ddof=1) if norm.shape[1] > 1 else np.zeros_like(mu)

    n_samples = norm.shape[1]
    n_params = 1 if design is None else int(np.linalg.matrix_rank(design))
    resid_df = max(n_samples - n_params, 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        mom = (var - mu) / np.square(mu)
    mom = np.where(np.isfinite(mom), mom, np.nan)
    mom = np.clip(mom, 1e-8, 10.0)

    # Parametric trend, fitted on features with enough signal to inform it.
    ok = np.isfinite(mom) & (mu > 1.0)
    if ok.sum() >= 10:
        A = np.column_stack([1.0 / mu[ok], np.ones(int(ok.sum()))])
        coef, *_ = np.linalg.lstsq(A, mom[ok], rcond=None)
        a, b = float(max(coef[0], 0.0)), float(max(coef[1], 1e-8))
    else:
        a, b = 0.0, float(np.nanmedian(mom)) if np.isfinite(np.nanmedian(mom)) else 0.1
    with np.errstate(divide="ignore", invalid="ignore"):
        trend = np.clip(a / np.maximum(mu, 1e-8) + b, 1e-8, 10.0)

    # Shrink harder when residual degrees of freedom are scarce.
    w = shrink * min(1.0, resid_df / 3.0)
    final = np.exp(w * np.log(np.where(np.isfinite(mom), mom, trend)) + (1.0 - w) * np.log(trend))

    return pd.DataFrame(
        {
            "base_mean": mu,
            "dispersion_mom": mom,
            "dispersion_trend": trend,
            "dispersion": np.clip(final, 1e-8, 10.0),
        },
        index=wide.index,
    ).assign(trend_a=a, trend_b=b, shrink_weight=w, residual_df=resid_df)


def _fit_nb_glm(
    y: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    alpha: float,
    *,
    max_iter: int = 40,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """IRLS fit of a negative-binomial GLM with log link and known dispersion.

    Returns coefficients, their covariance, and whether the fit converged.
    """
    p = X.shape[1]
    # Start from the log of the offset-adjusted mean, which is far closer to the
    # optimum than zeros and avoids the first-step overflow that a naive start
    # produces on high-count features.
    start = np.log(max(y.mean(), 0.5)) - offset.mean()
    beta = np.zeros(p)
    beta[0] = start

    for _ in range(max_iter):
        eta = X @ beta + offset
        eta = np.clip(eta, -50.0, 50.0)
        mu = np.exp(eta)
        # NB variance: mu + alpha * mu^2
        V = mu + alpha * np.square(mu)
        W = np.square(mu) / np.maximum(V, 1e-12)
        z = eta - offset + (y - mu) / np.maximum(mu, 1e-12)

        XtW = X * W[:, None]
        hess = X.T @ XtW
        rhs = XtW.T @ z
        try:
            new_beta = np.linalg.solve(hess, rhs)
        except np.linalg.LinAlgError:
            return beta, np.full((p, p), np.nan), False

        if not np.all(np.isfinite(new_beta)):
            return beta, np.full((p, p), np.nan), False
        delta = float(np.max(np.abs(new_beta - beta)))
        beta = new_beta
        if delta < tol:
            try:
                return beta, np.linalg.inv(hess), True
            except np.linalg.LinAlgError:
                return beta, np.linalg.pinv(hess), True

    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hess)
    return beta, cov, False


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, NaN-safe.

    Features whose p-value is NaN (a failed fit) are excluded from the
    adjustment rather than treated as 1.0, because inflating the denominator
    with features that were never tested costs real power.
    """
    p = np.asarray(p, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    vals = p[ok]
    n = vals.size
    order = np.argsort(vals, kind="mergesort")
    ranked = vals[order]
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    result = np.empty(n)
    result[order] = np.clip(adj, 0.0, 1.0)
    out[ok] = result
    return out


@dataclass
class DeResult:
    """Differential expression results with the choices that produced them."""

    table: pd.DataFrame
    size_factors: pd.Series
    contrast: str
    n_features: int
    n_failed: int
    reference_features_used: str

    def significant(self, *, alpha: float = 0.05, min_lfc: float = 0.0) -> pd.DataFrame:
        t = self.table
        keep = (t["padj"] < alpha) & (t["log2_fold_change"].abs() >= min_lfc)
        return t[keep.fillna(False)].sort_values("padj")


def differential_expression(
    counts: pd.DataFrame,
    sample_table: pd.DataFrame,
    *,
    condition_col: str,
    reference_level: str,
    test_level: str,
    normalise_on: str = "gene",
    shrink: float = 0.5,
) -> DeResult:
    """Two-group negative-binomial test over the whole feature table.

    Parameters
    ----------
    normalise_on
        Feature type used to estimate size factors. Defaults to ``gene`` for the
        reason in the module docstring: TE-only normalisation divides out the
        very signal being measured. Pass ``None`` to use every feature, which is
        appropriate only when the table holds no genes.
    """
    wide = to_wide(counts)
    if wide.empty:
        raise ValueError("count table is empty")

    samples = sample_table.set_index("sample_id")
    missing = [s for s in wide.columns if s not in samples.index]
    if missing:
        raise ValueError(f"sample table is missing {missing}")
    if condition_col not in samples.columns:
        raise ValueError(f"sample table has no column {condition_col!r}")

    cond = samples.loc[list(wide.columns), condition_col].astype(str)
    keep_samples = cond[cond.isin([reference_level, test_level])].index
    if len(keep_samples) < 2:
        raise ValueError(
            f"need at least two samples across {reference_level!r} and {test_level!r}; "
            f"found levels {sorted(cond.unique())}"
        )
    wide = wide[list(keep_samples)]
    cond = cond.loc[list(keep_samples)]

    if cond.nunique() < 2:
        raise ValueError(f"only one condition level present after filtering: {cond.unique()}")

    # Size factors from the reference feature class.
    ref_index: pd.Index | None = None
    ref_label = "all features"
    if normalise_on:
        ref_ids = counts.loc[counts["feature_type"] == normalise_on, "feature_id"].unique()
        if len(ref_ids) >= 10:
            ref_index = pd.Index(ref_ids)
            ref_label = f"{normalise_on} features (n={len(ref_ids)})"
        else:
            ref_label = f"all features (too few {normalise_on} features: {len(ref_ids)})"
    sf = median_of_ratios_size_factors(wide, reference_features=ref_index)

    design = np.column_stack(
        [np.ones(len(keep_samples)), (cond.to_numpy() == test_level).astype(np.float64)]
    )
    disp = estimate_dispersions(wide, sf, design=design, shrink=shrink)

    offset = np.log(sf.reindex(wide.columns).to_numpy(dtype=np.float64))
    mat = wide.to_numpy(dtype=np.float64)

    lfc = np.full(mat.shape[0], np.nan)
    se = np.full(mat.shape[0], np.nan)
    converged = np.zeros(mat.shape[0], dtype=bool)

    alphas = disp["dispersion"].to_numpy()
    for i in range(mat.shape[0]):
        y = mat[i]
        if y.sum() == 0:
            continue
        beta, cov, ok = _fit_nb_glm(y, design, offset, float(alphas[i]))
        converged[i] = ok
        if np.all(np.isfinite(cov)) and cov[1, 1] > 0:
            lfc[i] = beta[1] / np.log(2.0)
            se[i] = np.sqrt(cov[1, 1]) / np.log(2.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.where(se > 0, lfc / se, np.nan)
    pvals = 2.0 * stats.norm.sf(np.abs(stat))
    pvals = np.where(np.isfinite(stat), pvals, np.nan)

    ftype = (
        counts.drop_duplicates("feature_id")
        .set_index("feature_id")["feature_type"]
        .astype(str)
        .reindex(wide.index)
    )

    table = pd.DataFrame(
        {
            "feature_id": wide.index,
            "feature_type": ftype.to_numpy(),
            "base_mean": disp["base_mean"].to_numpy(),
            "log2_fold_change": lfc,
            "lfc_se": se,
            "stat": stat,
            "pvalue": pvals,
            "padj": benjamini_hochberg(pvals),
            "dispersion": alphas,
            "converged": converged,
        }
    ).reset_index(drop=True)

    return DeResult(
        table=table,
        size_factors=sf,
        contrast=f"{test_level} vs {reference_level}",
        n_features=int(mat.shape[0]),
        n_failed=int((~converged).sum()),
        reference_features_used=ref_label,
    )


def export_for_deseq2(
    counts: pd.DataFrame, sample_table: pd.DataFrame, out_dir: str
) -> dict[str, str]:
    """Write a counts matrix and column data for DESeq2 or edgeR.

    The intended path for anything headed to a manuscript: this package's own
    GLM is for pipeline self-containment, and the established tools should carry
    the published result.
    """
    from pathlib import Path

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    wide = to_wide(counts)
    counts_path = d / "counts_matrix.tsv"
    coldata_path = d / "coldata.tsv"
    wide.to_csv(counts_path, sep="\t")
    sample_table.set_index("sample_id").loc[list(wide.columns)].to_csv(coldata_path, sep="\t")
    return {"counts": str(counts_path), "coldata": str(coldata_path)}
