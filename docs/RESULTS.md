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

## 4. What these results do not show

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

**No dormancy or survival result is reported here.** GSE231776 is a fibroblast
transformation series: it has no dormant compartment and no clinical follow-up.
The dormancy and survival modules are unit-tested and validated against
`lifelines`, and the CLI runs them end to end on the bundled fixtures, but this
page contains **no claim** that a dormancy–immunogenicity axis predicts relapse.
Establishing that needs a breast cancer cohort with event-free survival and
locus-resolved TE quantification, which is precisely the analysis the advertised
project would carry out on AllClear data.

**The built-in marker sets are not a published classifier.** See the provenance
note in `src/dormite/scoring.py`. Supply a published G0-arrest signature via
`--signatures` for any real dormancy scoring.
