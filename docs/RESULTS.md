# Results

Every number on this page was produced by this repository from public data
downloaded at run time. Nothing is quoted from a paper, and nothing is
simulated. The run that produced them is described in §0.

> **Read §4 before using any of this.** It lists what these results do *not*
> show, including one dataset limitation that materially weakens the
> per-feature statistics.

---

## 0. Provenance of this run

| Input | Source | Size |
|---|---|---|
| RepeatMasker annotation | NCBI `GCF_000001405.40_GRCh38.p14_rm.out.gz` | 187.9 MB |
| Gene annotation | NCBI `GCF_000001405.40_GRCh38.p14_genomic.gtf.gz` | 57.0 MB |
| Sequence-to-chromosome map | NCBI `..._assembly_report.txt` | 0.1 MB |
| Gene + TE-subfamily counts | GEO **GSE231776**, `GSE231776_TEtranscripts_combined_cntTable.txt.gz` | 849 kB |
| Locus-level TE counts | GEO **GSE231776**, `GSE231776_telescope_combined_cntTable.txt.gz` | 233 kB |

Reproduce with `python scripts/fetch_data.py` followed by
`snakemake --cores 4 --configfile config/config.yaml`. NCBI data is subject to
[NCBI's disclaimer and copyright notice](https://www.ncbi.nlm.nih.gov/home/about/policies/).

Resources used: 28 s to parse 5,751,543 RepeatMasker records; 2 min 12 s for the
annotated genome-wide IR-*Alu* catalogue; peak 5.4 GB RAM on 2 cores.

---

## 1. The GRCh38 transposable element landscape

Parsing the full RepeatMasker annotation and keeping the main chromosomes, after
excluding simple repeats, low-complexity regions, satellites and structural RNAs:

| | count |
|---|---:|
| records in file | 5,751,543 |
| retained on chr1–22, X, Y | **4,546,247** |
| excluded by repeat class | 836,173 |

By class: SINE 1,753,563 · LINE 1,531,597 · LTR 736,406 · DNA 515,542.
By family: **Alu 1,181,095** · L1 963,411 · MIR 564,340 · L2 486,674 ·
ERVL-MaLR 346,331 · hAT-Charlie 258,350 · ERV1 178,525 · ERVL 163,629.

---

## 2. Inverted-repeat pair catalogue

With the default parameters (`max_gap` 10 kb, `min_arm_len` 100 bp, same-family
pairs only, at most 5 partners per element):

| family | elements | IR pairs | pairs per element |
|---|---:|---:|---:|
| **Alu** | 1,181,095 | **1,789,466** | **1.52** |
| L1 | 963,411 | 819,460 | 0.85 |
| MIR | 564,340 | 392,864 | 0.70 |
| L2 | 486,674 | 241,693 | 0.50 |
| ERVL-MaLR | 346,331 | 191,173 | 0.55 |
| hAT-Charlie | 258,350 | 86,366 | 0.33 |
| ERV1 | 178,525 | 78,873 | 0.44 |
| **total** | | **3,599,895** | |

*Alu* forms inverted pairs at nearly twice the per-element rate of any other
family. That is the expected consequence of *Alu* being both the most numerous
and the shortest element class — two short elements fit inside a 10 kb window
far more often than two 6 kb L1s do — and it is consistent with IR-*Alu*s, rather
than L1, being the reported dominant source of immunogenic duplex RNA.

### 2.1 Transcript context

Classified against 182,926 transcripts and 143,764 derived 3′ UTR blocks:

| context | pairs | share |
|---|---:|---:|
| shared intron | 966,281 | 54.00% |
| intergenic | 763,043 | 42.64% |
| shared transcript (other) | 55,163 | 3.08% |
| **shared 3′ UTR** | **4,979** | **0.28%** |

1,026,423 pairs (57.36%) lie inside a single transcript, spread over 21,402
distinct host genes. **1,284 genes carry an IR-*Alu* pair wholly inside their 3′
UTR** — the configuration repeatedly implicated in nuclear retention and MDA5
activation. That count is in the range reported for human 3′ UTR IR-*Alu* genes
by independent annotation efforts, which is a useful external sanity check on
the pipeline rather than a finding of its own.

**How exact each class is.** The 3′ UTR class is computed in two passes: a fast
sweep tests each member against the union of all 3′ UTR blocks, then a
refinement demands that **one** transcript's own UTR covers both members, since
only then can the pair fold back within a single RNA molecule. The refinement
demoted 215 of 5,194 loose candidates, leaving 4,979. The ``shared_intron``
class is deliberately conservative in the opposite direction: it requires that
neither member touches *any* annotated exon, not merely none of the host
transcript's, so a pair that is intronic in its host but overlaps some other
overlapping transcript's exon is reported as ``shared transcript``. That count
is an under-estimate, never an over-estimate.

### 2.2 An internal validation the scoring heuristic could have failed

`duplex_score` is computed from arm length, gap, divergence and family identity
only. It has **no knowledge of transcript context**. Yet the context classes
separate on it:

| context | median duplex score | median gap (bp) |
|---|---:|---:|
| **shared 3′ UTR** | **0.7598** | **1,205** |
| shared intron | 0.7226 | 2,729 |
| intergenic | 0.7161 | 3,143 |
| shared transcript (other) | 0.7102 | 3,632 |

3′ UTR pairs are the tightest (median gap 1,205 bp against 2,729 bp intronic)
and score highest. The two measurements are not independent — gap enters the
score — so this is not strong evidence. What it does show is that the class the
literature singles out as the immunogenic one is also the class this independent
annotation ranks first, which is the direction the heuristic needed to get
right.

![Inverted-repeat element pairs in GRCh38.p14](figures/ir_alu_catalogue.png)

**Figure 1. Inverted-repeat element pairs in GRCh38.p14.**
(a) Duplex potential score by transcript context; black bar is the median.
(b) Separation between paired elements, same groups.
(c) Inverted-repeat pairs per element by repeat family.
3' UTR pairs score highest (median 0.760 against 0.723 for intronic) and sit
closest together (median gap 1,205 bp against 2,729 bp), although gap enters the
score, so the two measurements are not independent. *Alu* forms 1.52 pairs per
element against 0.85 for L1. Pairs per class: 3' UTR 4,979; intron 966,281;
transcript 55,163; intergenic 763,043, after the exact 3' UTR refinement. `duplex_score` is a monotone ranking
heuristic over arm length, gap, divergence and family identity, computed with no
knowledge of transcript context; it is not a free energy.

### 2.3 Exon overlap

Measured against the real NCBI exon annotation:

| family | loci | touch an exon | ≥50% exonic |
|---|---:|---:|---:|
| Alu | 1,181,095 | 2.90% | 2.31% |
| L1 | 963,411 | 2.69% | 2.01% |

Roughly 3% of elements overlap an exon at all. Published benchmarking reports
that TE-only locus quantifiers, which model TE features without the competing
gene annotation, assign on the order of 40% of total TE signal to exon-
overlapping loci. Those two figures together are the whole argument for the
`--flag-exonic` partition: a ~3% minority of loci absorbing a ~40% majority of
signal means a locus-level TE result that is not re-checked without exonic loci
is, in large part, a gene result.

---

## 3. TE de-repression through stepwise transformation (GSE231776)

Human BJ fibroblasts transduced serially with hTERT, SV40 and HRAS^G12V, with
depositor-supplied gene and TE-subfamily counts. Size factors estimated on the
23,018 gene features, never on TEs (see `de.py`). Independent filtering left
3,358 TE subfamilies and 23,018 genes.

| contrast | TE subfamilies: median log2FC | % up | genes: median log2FC | % up |
|---|---:|---:|---:|---:|
| hTERT vs EP | **+0.773** | 87.8% | +0.027 | 52.7% |
| SV40 vs EP | **+0.797** | 85.9% | +0.042 | 51.9% |
| HRAS vs EP | **+0.834** | 85.1% | +0.023 | 51.0% |

The TE distribution shifts upward at every step while the gene distribution
stays centred on zero, which is what gene-based normalisation is supposed to
deliver. Comparing the two distributions directly for the fully transformed
contrast: Mann–Whitney U = 54,387,972, one-sided p < 1 × 10⁻³⁰⁰, median shift
**+0.811 log2 units**.

By element class in the HRAS contrast:

| | subfamilies tested | median log2FC |
|---|---:|---:|
| L1 | 131 | **+0.957** |
| Alu | 51 | +0.540 |

L1 rises more than *Alu*, reproducing the published emphasis of this dataset on
LINE-1 as the element class most strongly de-repressed during transformation.

---

![TE de-repression through stepwise transformation](figures/te_derepression_GSE231776.png)

**Figure 2. Transposable element de-repression through stepwise transformation
(GSE231776, n = 10).**
(a) log2 fold change against parental fibroblasts for TE subfamilies and genes at
each transformation step; black bar is the median of all values, dashed line is
no change. The y axis is clipped to +/-5 because 1,470 of 78,677 feature-contrasts
(1.9%) lie beyond and would flatten every distribution; medians are computed on
all values, not the drawn subset.
(b) Median log2 fold change per TE family in the HRAS contrast, with the number
of tested subfamilies in each tick label. Only true TE classes are shown, so the
simple-repeat and tRNA entries present in the count file are excluded.
Size factors were estimated on gene features alone. The single parental sample
limits per-feature power; see section 4.

---

## 4. Dormancy scoring and survival in a 3,273-patient cohort (GSE96058)

This section exists because survival machinery that has never been run on
patient data is an untested claim. It is the one place in this repository where
a clinical endpoint is analysed, and the result is a **null** — reported as
such.

### 4.1 Cohort

SCAN-B (GEO `GSE96058`) is a population-based Swedish cohort of primary breast
cancers with RNA-seq and clinical follow-up. The deposit carries 3,409
libraries; 136 of these are technical replicates of patients already present, so
they are dropped, leaving **3,273 patients and 336 deaths**, with a median
follow-up of **4.35 years** (maximum 6.77). All 89 marker genes used by the
scoring module are present in the expression matrix.

Two properties of this cohort bound what it can answer, and both are stated
before any result:

* The endpoint is **overall survival, not relapse-free survival**. Dormancy is a
  hypothesis about *late relapse*; overall survival over 4.35 years is not the
  endpoint the hypothesis is about.
* The expression is **gene-level**, so `ir_dsrna_load` cannot be computed and no
  TE-expression survival claim is made.

### 4.2 Design, fixed before the models were fitted

Three scores are tested: a G0-arrest score (`dormancy_score`), an ADAR-buffering
score (`adar_buffer_score`, editing and decay capacity against dsRNA sensing)
and an interferon score. Each is standardised across patients, so every hazard
ratio below is *per standard deviation*.

Each score is fitted twice: alone, and with age, log2 tumour size, nodal status,
histological grade, ER status, HER2 status and PAM50 subtype. **The adjusted
model is the test that matters.** A score built from arrest and proliferation
markers is close to the inverse of proliferation, and proliferation is already
the dominant prognostic axis in breast cancer through grade and PAM50 subtype.
An unadjusted association would therefore tell us nothing we did not know. The
three adjusted models are the primary tests, and their p-values are
Benjamini–Hochberg corrected across those three.

### 4.3 The scores measure what they claim to

A null result is only interpretable if the instrument works, so the arrest score
is first checked against orthogonal clinical annotation. It orders exactly as a
proliferation-inverse score must, and nothing about the ordering was fitted:

| Grouping | Mean arrest score, low to high |
|---|---|
| Histological grade | G3 −0.74, G2 +0.32, G1 +0.85 |
| Ki67 status | high −0.43, low +0.61 |
| PAM50 subtype | Basal −1.13, LumB −0.86, Her2 −0.60, LumA +0.62, Normal +0.81 |

The covariates behave as the literature requires too: age HR 2.12 per decade,
tumour size HR 1.61 per doubling, Basal subtype HR 3.00 (all p < 1e-4).

Finally, the Cox implementation itself was checked against `lifelines` on this
cohort, not only on fixtures: across all 12 coefficients of the adjusted model
the largest absolute difference is **1.4e-06**, the log-likelihoods agree to six
decimal places (−1878.937304), and the p-value for the score term is identical
to four significant figures (0.7403).

### 4.4 Result

![Dormancy score and overall survival in SCAN-B](figures/survival_scanb.png)

| Score | Model | n | deaths | HR per SD (95% CI) | p | BH p | PH p |
|---|---|---|---|---|---|---|---|
| G0-arrest | alone | 3,273 | 336 | **0.727 (0.656–0.804)** | 7.9e-10 | — | 0.012 |
| G0-arrest | adjusted | 2,833 | 268 | 0.970 (0.807–1.164) | 0.74 | 0.92 | 0.18 |
| ADAR buffering | alone | 3,273 | 336 | 0.960 (0.863–1.068) | 0.45 | — | 0.97 |
| ADAR buffering | adjusted | 2,833 | 268 | 0.955 (0.852–1.072) | 0.44 | 0.92 | 0.75 |
| Interferon | alone | 3,273 | 336 | 0.942 (0.845–1.051) | 0.28 | — | 0.87 |
| Interferon | adjusted | 2,833 | 268 | 0.994 (0.885–1.117) | 0.92 | 0.92 | 0.45 |

By tertile of the arrest score, five-year overall survival is 92.6% (high),
87.1% (mid) and 84.6% (low), log-rank p = 1.5e-08.

**The arrest score is strongly prognostic on its own and carries no information
beyond established clinical factors.** The hazard ratio moves from 0.727 to
0.970 and the p-value from 7.9e-10 to 0.74 once grade, subtype, size, nodal
status, age, ER and HER2 enter the model. This is the expected result, and
reporting the univariable p-value as a finding would have been wrong: it
measures proliferation, which grade and PAM50 already measure.

Neither dsRNA-axis score is prognostic in primary tumours, adjusted or not. A
pre-specified interaction, testing whether the ADAR-buffering axis matters more
in arrested tumours, is also null (HR 0.916, 95% CI 0.807–1.039, p = 0.17).

One caveat on the univariable arrest model: the scaled Schoenfeld test rejects
proportional hazards (p = 0.012), so its single hazard ratio averages over a
changing effect. The adjusted model, which is the inferential one, shows no
violation (p = 0.18).

### 4.5 What this does and does not establish

It establishes that the scoring and survival stages run correctly end to end on
a real cohort of thousands of patients, that the scores track the biology they
claim to, and that the Cox implementation matches a reference library on real
data.

It does not test the transposable element hypothesis at all. SCAN-B is
gene-level, so there is no TE measurement here; it is bulk primary tumour, not
disseminated tumour cells in bone marrow; and the endpoint is overall survival
rather than late relapse.

That gap is the point. If a dormancy–dsRNA signal exists, this analysis shows it
is **not** visible in bulk primary tumours through gene-level markers and
established clinical factors — which is precisely the argument for measuring it
where the hypothesis actually lives: at locus resolution, in disseminated
tumour cells, against relapse. That is the advertised project.

Reproduce with:

```bash
python scripts/fetch_scanb.py --out-dir data     # ~600 MB streamed, filtered to 87 genes
python scripts/survival_scanb.py                 # writes results/scanb_survival.{json,tsv}
python scripts/figure_survival.py                # writes docs/figures/survival_scanb.png
```

## 5. What these results do not show

**The per-feature statistics in §3 are underpowered, and the reason is the
dataset.** GSE231776 contains a **single** EP parental sample. With one
reference replicate, per-feature dispersion is barely identifiable, and only 14
TE subfamilies reach FDR < 0.05 in the HRAS contrast even though 85% of them
move upward. The distributional result (Mann–Whitney across thousands of
features) is robust to this; the per-subfamily calls are not, and should not be
quoted as a list of significantly changed subfamilies. This is a limitation of
the public data, not of the method, and it is exactly why the pipeline reports
the distribution alongside the per-feature table.

**§2 is annotation, not expression.** The 1.79 million IR-*Alu* pairs are
sequence configurations that *could* form duplexes if transcribed. Whether any
given pair is transcribed in any given sample is an expression question, and
answering it requires locus-level counts joined to this catalogue by coordinate
(`scoring.crosswalk_by_overlap`). No such join is demonstrated here, because the
locus-level matrix in GSE231776 uses Telescope's cytoband-style LINE-1
identifiers, which carry no coordinates; resolving them needs the Telescope
annotation file the depositors ran, which is not in the GEO record.

**`duplex_score` is not a free energy.** It is a transparent monotone ranking
heuristic over four annotation features, as §3.2 of `ARCHITECTURE.md` states.
For thermodynamics, feed the emitted pair coordinates to `RNAduplex`,
`einverted` or `dsRNAscan`.

**No TE-expression survival result is reported here, and §4 is not one.** §4
analyses a real cohort of 3,273 patients, but with gene-level expression and
overall survival: it tests the dormancy and dsRNA *scores*, not transposable
element expression, and it returns a null once established clinical factors are
in the model. GSE231776 (§3) is a fibroblast transformation series with no
dormant compartment and no clinical follow-up. So this page contains **no
claim** that a dormancy–immunogenicity axis predicts relapse. Establishing that
needs a breast cancer cohort carrying event-free survival *and* locus-resolved
TE quantification — a combination that is not public in the form this analysis
requires, and precisely the analysis the advertised project would carry out on
AllClear data.

**The built-in marker sets are not a published classifier.** See the provenance
note in `src/dormite/scoring.py`. Supply a published G0-arrest signature via
`--signatures` for any real dormancy scoring.
