# dormiTE

**Locus-level transposable element programmes and inverted-repeat dsRNA potential in dormant cancer cells.**

[![CI](https://github.com/miracleayomide0203-design/dormite/actions/workflows/ci.yml/badge.svg)](https://github.com/miracleayomide0203-design/dormite/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org)

---

## The question

Breast cancer cells can sit dormant in bone marrow for years before reactivating
to cause relapse. Dormancy is a reversible G0/G1-arrested state, and disseminated
tumour cells (DTCs) in that state are both the seed of late relapse and largely
invisible to current treatment.

Separately, transposable elements are de-repressed in cancer, and de-repressed TE
transcripts can be immunogenic: inverted-repeat *Alu* pairs fold back into
double-stranded RNA, are sensed by MDA5, and trigger an interferon response —
"viral mimicry" — which ADAR1 editing defuses.

These two literatures do not meet. This repository asks the question that sits
between them:

> **Do G0-arrested cancer cells carry a distinct locus-resolved transposable
> element programme, and is the *immunogenic fraction* of that programme — the
> part capable of forming inverted-repeat dsRNA — associated with relapse?**

---

## What dormiTE is, and what it is not

Being precise about this matters more than being impressive about it.

**dormiTE does not quantify transposable elements.** Locus-level TE
quantification from short reads is a solved problem with mature tools
(TEtranscripts, TElocal, SQuIRE, Telescope, and MAJEC, which models gene and TE
features jointly). dormiTE *consumes* their output.

**dormiTE does not predict RNA structure.** Genome-wide dsRNA structure
prediction has been done at scale by `dsRNAscan`, whose authors released a human
dsRNAome of over five million predicted structures. dormiTE's `duplex_score` is
a transparent monotone *ranking heuristic*, clearly labelled as such, and the
package emits pair coordinates so a real folding tool can be run on them.

**dormiTE is the integration layer.** It is the tested, reproducible path from
locus-level TE counts to a clinically interpretable statistic — the step none of
the tools above performs, and the step the question above requires.

---

## Headline results

Produced by this repository from public data downloaded at run time. Full
numbers, methods and limitations in [`docs/RESULTS.md`](docs/RESULTS.md).

**A genome-wide inverted-repeat catalogue from real GRCh38 annotation.** Parsing
all 5,751,543 RepeatMasker records gives 4,546,247 TE loci on the main
chromosomes, from which dormiTE builds **3,599,895 inverted-repeat pairs**,
including **1,789,466 IR-*Alu* pairs**. *Alu* forms inverted pairs at 1.52 per
element against 0.85 for L1 — consistent with IR-*Alu*s, not L1, dominating
immunogenic duplex RNA.

![Inverted-repeat element pairs in GRCh38.p14](docs/figures/ir_alu_catalogue.png)

**1,284 human genes carry an IR-*Alu* pair wholly inside their 3′ UTR**, the
configuration implicated in nuclear retention and MDA5 activation.

**An internal check the heuristic could have failed.** `duplex_score` is
computed from arm length, gap, divergence and family alone, with no knowledge of
transcript context. The 3′ UTR class nonetheless comes out tightest (median gap
1,205 bp against 2,729 bp for intronic pairs) and highest-scoring (0.760 against
0.723) — the class the literature singles out is the class this independent
annotation ranks first.

**The exon-overlap argument, quantified.** Only **2.90%** of *Alu* loci touch an
exon, yet published benchmarking reports TE-only locus quantifiers assigning
~40% of TE signal to exon-overlapping loci. A ~3% minority of loci absorbing a
~40% majority of signal is why `--flag-exonic` exists: an unchecked locus-level
TE result is, in large part, a gene result.

**Reproduction of a published direction on independent data.** In GSE231776
(stepwise fibroblast transformation), TE subfamily expression shifts upward at
every step while genes stay centred (HRAS vs EP: TE median log2FC **+0.834**,
85.1% up; genes +0.023). TE versus gene shift: Mann–Whitney p < 1 × 10⁻³⁰⁰,
median **+0.811** log2 units. L1 rises more than *Alu* (+0.957 against +0.540),
matching that dataset's published emphasis.

**A survival result on 3,273 real patients — and it is a null.** Run on SCAN-B
(`GSE96058`; 336 deaths, 4.35 years median follow-up), a G0-arrest score is
strongly prognostic on its own (HR **0.727** per SD, 95% CI 0.656–0.804,
p = 7.9 × 10⁻¹⁰; five-year survival 92.6% against 84.6% by tertile) and carries
**no information beyond grade, PAM50 subtype, size, nodal status, age, ER and
HER2** (HR **0.970**, p = 0.74). The ADAR-buffering and interferon scores are
null throughout.

![Dormancy score and overall survival in SCAN-B](docs/figures/survival_scanb.png)

That null is the honest reading, and reporting the univariable p-value as a
discovery would have been wrong: the score measures proliferation, which grade
and PAM50 already measure. The arrest score orders exactly as it must by grade
(G3 −0.74 → G1 +0.85), Ki67 and subtype, and the Cox fit agrees with `lifelines`
to **1.4 × 10⁻⁶** across all 12 coefficients on this real cohort — so the null is
a null, not a broken pipeline.

> **This is not a test of the TE hypothesis.** SCAN-B is gene-level, so there is
> no TE measurement in it; it is bulk primary tumour, not disseminated tumour
> cells; and the endpoint is overall survival, not late relapse. That gap is the
> argument for the advertised project: if a dormancy–dsRNA signal exists, it is
> not visible in bulk primary tumours through gene-level markers, so it has to
> be measured at locus resolution, in DTCs, against relapse.
> `docs/RESULTS.md` §§4–5 state this and every other limitation plainly,
> including one dataset limitation that materially weakens the per-feature
> statistics above.

---

## Install

```bash
git clone https://github.com/miracleayomide0203-design/dormite.git
cd dormite
pip install -e ".[dev,plot,parquet]"
pytest -q
```

Python 3.11+. Runtime dependencies are numpy, pandas and scipy only.

## Quick start

```bash
# 1. Fetch and checksum every external input (the only networked step, ~250 MB)
python scripts/fetch_data.py

# 2. Run the pipeline
snakemake --cores 4 --configfile config/config.yaml
```

That runs annotation, the inverted-repeat catalogue, quantification with the
exon-overlap partition, scoring and differential expression, and reproduces the
numbers in [`docs/RESULTS.md`](docs/RESULTS.md). The survival and report stages
are **off by default**, because no public dataset here carries both event-free
survival and locus-resolved TE counts; set `clinical:` in the config to a table
of your own to switch them on.

Or stage by stage:

```bash
dormite annotate --rm-out data/rm.out.gz --gtf data/genomic.gtf.gz \
                 --chrom-map data/chrom_map.json --out te_loci.tsv.gz

dormite irpairs  --te-loci te_loci.tsv.gz --family Alu \
                 --transcripts transcripts.tsv.gz --exons exons.tsv.gz \
                 --three-utr three_utr.tsv.gz --out ir_pairs.tsv.gz

dormite quant    --input counts.txt.gz --format tetranscripts \
                 --te-loci te_loci.tsv.gz --flag-exonic --out counts.tsv.gz
dormite score    --counts counts.tsv.gz --ir-pairs ir_pairs.tsv.gz --out scores.tsv
dormite de       --counts counts.tsv.gz --samples samples.tsv \
                 --reference EP --test HRAS --out de.tsv.gz
dormite survival --scores scores.tsv --clinical clinical.tsv --out cox.tsv
```

Supported quantifier formats: `telescope_matrix`, `telescope_report`,
`tetranscripts`, `telocal`, `majec`, `squire`.

For recipes on your own data — bulk locus-level TE quantification, single-cell
DTC analysis, joining expression to the IR catalogue, and survival — see
[`docs/APPLYING_TO_NEW_DATA.md`](docs/APPLYING_TO_NEW_DATA.md).

---

## How it works

```
RepeatMasker .out ──┐
                    ├─► annotate ─► TE locus table (+ exon-overlap flags)
gene GTF ───────────┘                      │
                                           ├─► irpairs ─► IR pair catalogue
                                           │              (+ transcript context,
                                           │                 duplex score)
quantifier output ─► quant ─► count table ─┤
                                           ├─► score ─► dormancy_score
                                           │            ir_dsrna_load
                                           │            adar_buffer
                                           ├─► de ─────► joint gene+TE results
                                           └─► survival ► Cox / KM / PH check
```

### Three design decisions worth knowing about

**Normalisation spans genes and TEs together.** Size factors estimated on TE
features alone are estimated from a set whose total is the quantity under study:
if a condition genuinely raises global TE output, TE-only normalisation divides
that signal straight back out. Genes are the stable reference.
`tests/test_de.py::test_gene_restricted_normalisation_resists_global_te_shift`
demonstrates the failure directly.

**`ir_dsrna_load` is a fraction, not a magnitude.** Reporting duplex-forming TE
counts alone would restate total TE output, which is already-known biology. The
ratio separates a shift in the *immunogenic composition* of the TE programme
from a shift in its size — different biology that must not collapse into one
number.

**Efron tie handling is the default in the Cox model.** Follow-up is recorded in
months or years, so tied event times are the rule. Breslow's approximation is
biased toward zero as ties accumulate; defaulting to it would shrink every
hazard ratio in a clinical cohort.

---

## Validation

251 tests. Five layers, in increasing order of how much they can embarrass us.

| Layer | What it does |
|---|---|
| **Property-based equivalence** | Hypothesis generates thousands of adversarial locus layouts — zero gaps, nesting, shared coordinates, dense clusters — and asserts the O(n log n) windowed sweep returns *exactly* what a brute-force O(n²) reference returns. An off-by-one in either binary search is caught here and nowhere else. |
| **Synthetic ground truth** | Known IR pairs planted at known gaps must be recovered exactly; `duplex_score` monotonicity in all four inputs is asserted. |
| **External cross-validation** | Cox coefficients, standard errors, log-likelihood, Kaplan–Meier and log-rank are checked against `lifelines`. The stronger, library-independent check also runs: the score function must vanish at the fitted optimum. |
| **Simulated ground truth for DE** | Negative-binomial counts with known fold changes: the method must recover the magnitude, the direction, and control FDR under the null. |
| **Reproduction on real data** | Published directions recovered on GSE231776; see `docs/RESULTS.md`. |
| **External cross-validation on a real cohort** | The Cox fit is checked against `lifelines` again on SCAN-B's 3,273 patients, not only on fixtures: all 12 coefficients agree to 1.4e-06 and the log-likelihoods to six decimals. |

How to run each of these, and how to break the package on purpose to check the
tests really catch it, is in [`docs/TESTING.md`](docs/TESTING.md).

CI runs lint (`ruff`), format check, strict type check (`mypy --strict`), the
full suite on Python 3.11–3.13 with an 80% coverage floor, and a CLI smoke test
that drives all six subcommands end to end on bundled fixtures.

Every stage writes `provenance_<stage>.json` with the package version,
parameters and SHA-256 of every input. Every downloaded file is recorded in
`data/manifest.json`, which is committed; the data is not.

---

## Repository layout

```
src/dormite/
  schemas.py     five data contracts, validated on every boundary crossing
  annotation.py  RepeatMasker and GTF parsing; interval indexing
  irpairs.py     the inverted-repeat sweep and duplex scoring
  quant.py       quantifier readers; exon-overlap partitioning
  scoring.py     dormancy, IR-dsRNA load, ADAR buffering, permutation nulls
  de.py          negative-binomial GLM over the joint feature space
  survival.py    Cox (Efron), Kaplan–Meier, log-rank, Schoenfeld PH test
  cli.py         six subcommands, each writing provenance
workflow/        Snakemake DAG
docs/            ARCHITECTURE.md (design spec) · RESULTS.md (findings)
                 APPLYING_TO_NEW_DATA.md (recipes for bulk, single-cell, survival)
tests/           251 tests, including property-based and simulation suites
```

---

## Limitations

Stated here, not buried. [`docs/RESULTS.md`](docs/RESULTS.md) §5 has the full
list.

- The IR pair catalogue is **annotation, not expression**: these are
  configurations that *could* form duplexes if transcribed.
- Joining expression to the catalogue needs the quantifier's own annotation
  coordinates. Identifier text cannot be guessed, and `ir_dsrna_load` raises
  rather than silently returning zero on a mismatch.
- `duplex_score` is a ranking heuristic, not a free energy.
- The built-in dormancy marker sets are curated canonical markers for
  runnability, **not** a published classifier. Supply a published G0-arrest
  signature via `--signatures` for real work.
- The bundled GLM is for pipeline self-containment. For a manuscript, use
  `--export-deseq2` and run DESeq2 or edgeR.
- The SCAN-B survival analysis uses **overall** survival and **gene-level**
  expression. It tests the dormancy and dsRNA scores, not TE expression, and its
  adjusted result is null. No cohort with event-free survival *and*
  locus-resolved TE counts is public in the form this analysis needs.
- Long-read isoform discovery is out of scope.

---

## Acknowledgements

dormiTE stands on work it does not reimplement, and the right way to use it is
alongside the following rather than instead of them:

- **RepeatMasker** and NCBI, for the repeat annotation distributed with each
  genome assembly.
- **TEtranscripts / TElocal**, **SQuIRE**, **Telescope**, **Stellarscope** and
  **MAJEC** for TE quantification; **scTE** and Stellarscope for single-cell.
- **dsRNAscan** and the human dsRNAome, for genome-wide dsRNA structure
  prediction — the resource to consult when `duplex_score`'s ranking is not
  enough and a real duplex calculation is needed.
- The **G0-arrest signature** literature, for validated transcriptional
  quiescence scoring.
- **lifelines**, used as the external reference for the survival models.
- GEO depositors, and **NCBI**
  ([disclaimer and copyright notice](https://www.ncbi.nlm.nih.gov/home/about/policies/)).

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the upstream tools above.

## License

Apache 2.0. See [`LICENSE`](LICENSE).
