# dormiTE — Architecture and Design Specification

**Version:** 1.0 (specification frozen before implementation)
**Target project:** *Exploring Activation and Clinical Relevance of Transposable Elements in Dormant Breast Cancer Cells* — PhD scholarship, A/Prof Heather Lee, School of Biomedical Science and Pharmacy, University of Newcastle / Hunter Medical Research Institute, within the AllClear Consortium.

---

## 0. Statement of scope, and what this is *not*

This document is deliberately explicit about the boundary between what `dormiTE`
contributes and what it consumes, because overclaiming in a computational
project is both easy and fatal.

`dormiTE` **does not** introduce a new transposable-element quantifier. Locus-level
TE quantification from short reads is an actively solved problem with several
mature tools (TEtranscripts, TElocal, SQuIRE, Telescope, and most recently MAJEC,
which models gene and TE features jointly and thereby removes most of the
exon-overlap contamination that affects TE-only locus quantifiers).

`dormiTE` **does not** introduce a new dsRNA structure predictor. Genome-wide
prediction of RNA duplex structure has been done at scale by `dsRNAscan`, whose
authors released a human dsRNAome of over five million predicted structures with
conservation, editing and machine-learning annotation.

`dormiTE` **is** an integration and inference layer. It answers a question that
none of the tools above addresses individually:

> Do non-proliferating (G0-arrested / dormant) breast cancer cells carry a
> distinct transposable-element programme, and is the **immunogenic fraction** of
> that programme — the part capable of forming inverted-repeat double-stranded
> RNA — associated with relapse?

That question is the stated hypothesis of the advertised project. The
contribution here is a tested, reproducible path from raw TE counts to a
clinically-interpretable statistic, not a reimplementation of anything that
already works.

### Design principles

1. **Every claim is a test.** Any statement the pipeline makes about data is
   backed by a unit test, a property test, or a reproduction of a published
   result on independent data.
2. **Fail loudly on malformed input.** Silent coercion of a count matrix is how
   wrong biology gets published. Validators run before computation, not after.
3. **No network at analysis time.** Data acquisition is a separate, cached,
   checksummed stage. Analysis is a pure function of files on disk.
4. **Determinism.** Same inputs, same version, same numbers. Seeds are explicit
   and recorded; no step depends on dictionary or filesystem ordering.
5. **The annotation is auditable.** Every inverted-repeat pair the pipeline calls
   can be traced to the two RepeatMasker records that produced it.

---

## 1. Biological and methodological background

Four established findings define the design space.

**TEs are de-repressed in cancer, and breast cancer is a relatively high-TE
tumour type.** Loss of DNA methylation over repetitive sequence is an early event
in transformation, and TE transcription rises as cells progress through it.

**De-repressed TE transcripts can be immunogenic through "viral mimicry".**
Retroelement transcripts form double-stranded RNA that is sensed by MDA5
(*IFIH1*) and RIG-I (*DDX58*), driving a type I/III interferon response that
costs the cancer cell fitness. Critically, the dominant source of this
drug-induced immunogenic dsRNA is not LINE-1 but **inverted-repeat *Alu* pairs**
(IR-*Alu*s): two *Alu* elements in opposite orientation, close enough on the same
transcript to fold back into a duplex. ADAR1 deaminates these duplexes and
destabilises them, establishing a negative-feedback loop — which is why
IR-*Alu*-high, ADAR1-dependent tumours are a therapeutic vulnerability.

**Dormancy is a reversible G0/G1-arrested state, and it is quantifiable from
transcriptomes.** A transcriptional G0-arrest signature derived across multiple
forms of quiescence separates arrested from cycling cells in both bulk and
single-cell RNA-seq, and G0 arrest in primary breast tumours carries prognostic
weight.

**Locus matters more than subfamily.** Aggregating to subfamily level ("AluSx is
up") discards the information needed for every downstream question: which
transcript the element sits in, whether it has an inverted partner, whether it
overlaps a host exon. Subfamily-level analysis cannot in principle answer the
immunogenicity question.

### The gap

These four literatures do not meet. No published work asks whether the
**dormant state specifically** carries a distinct locus-resolved TE programme, nor
whether the IR-dsRNA-forming fraction of that programme — as opposed to bulk TE
expression — stratifies relapse risk. The dormancy field measures arrest; the TE
field measures expression; the viral-mimicry field measures interferon. The
integration is missing, and it is the integration that the advertised project
needs.

---

## 2. Data contracts

Every module reads and writes one of five tables. These schemas are the API;
changing one is a breaking change and must bump the major version.

### 2.1 `TeLocusTable`
One row per annotated TE locus. Produced by `dormite annotate` from a
RepeatMasker `.out` file.

| column | type | constraint |
|---|---|---|
| `te_id` | str | unique, non-null |
| `chrom` | str | non-null |
| `start` | int64 | 0-based, inclusive, `>= 0` |
| `end` | int64 | 0-based, exclusive, `> start` |
| `strand` | category | `+` or `-` |
| `repeat_name` | str | element name, e.g. `AluSx1` |
| `repeat_class` | str | e.g. `SINE` |
| `repeat_family` | str | e.g. `Alu` |
| `divergence_pct` | float64 | `0 <= x <= 100`, milliDiv/10 |
| `length` | int64 | `end - start` |

### 2.2 `IrPairTable`
One row per inverted-repeat pair. Produced by `dormite irpairs`.

| column | type | meaning |
|---|---|---|
| `pair_id` | str | unique |
| `te_id_a`, `te_id_b` | str | FK to `TeLocusTable`; `a` is the upstream element |
| `chrom` | str | both members, same contig by construction |
| `gap_bp` | int64 | distance between inner edges; `>= 0` |
| `arm_len_min` | int64 | shorter of the two element lengths |
| `same_family` | bool | identical `repeat_family` |
| `family` | str | shared family where `same_family`, else `mixed` |
| `transcript_context` | category | `shared_intron`, `shared_3utr`, `shared_transcript`, `intergenic` |
| `host_gene_id` | str, nullable | gene whose transcript contains both |
| `duplex_score` | float64 | `0..1`, see §3.2 |

### 2.3 `CountTable` (canonical long form)
Produced by `dormite quant` from any supported quantifier output.

| column | type | meaning |
|---|---|---|
| `feature_id` | str | `te_id`, locus id, subfamily, or gene id |
| `feature_type` | category | `te_locus`, `te_subfamily`, `gene` |
| `sample_id` | str | |
| `count` | int64 | raw, `>= 0`; never normalised at this stage |

Wide matrices are an output view, never the internal representation. Long form
is what makes the gene/TE join, the exon-overlap flag and the per-sample
aggregations expressible without reshaping bugs.

### 2.4 `SampleTable`
| column | type |
|---|---|
| `sample_id` | str, unique |
| arbitrary covariates | any |
| `time` | float64, optional, `>= 0` (survival) |
| `event` | int64, optional, `{0,1}` (survival) |

### 2.5 `ScoreTable`
| `sample_id` | `score_name` | `value` | `n_features_used` | `method` |

---

## 3. Algorithms

### 3.1 Inverted-repeat pair detection (`dormite.irpairs`)

**Input:** `TeLocusTable`, optional transcript annotation, parameters.
**Output:** `IrPairTable`.

For each contig, elements are sorted by `start`. A forward sweep with a
right-expanding window emits every ordered pair (A, B) with `A.start <=
B.start` satisfying:

1. `B.start - A.end <= max_gap` (default 10,000 bp, covering the span over which
   intramolecular fold-back is plausible within one transcript)
2. `A.strand != B.strand` — **the inversion criterion**
3. `min(A.length, B.length) >= min_arm_len` (default 100 bp — below this a
   duplex arm is too short to engage MDA5)
4. family compatibility: `A.repeat_family == B.repeat_family` unless
   `allow_mixed_family=True`

Complexity is `O(n log n + k)` for `k` emitted pairs, not `O(n²)`: the window
advances monotonically and elements leave it permanently. This matters —
GRCh38 has ~1.2 million *Alu* elements and a naive pairwise scan is not viable.

**Overlapping elements** (`B.start < A.end`, common where RepeatMasker splits one
insertion into fragments) are excluded, because fragments of a single element are
not an inverted pair; they are one element reported twice.

**Pair explosion control.** In *Alu*-dense regions one element can pair with many
partners. Emitting all of them would make `duplex_score` sums
meaningless, so each element is capped at its `max_partners` best partners
(default 5), ranked by `duplex_score`. The cap is recorded in the output
provenance.

### 3.2 Duplex potential score

A deliberately simple, transparent, monotone score in `[0, 1]`:

```
duplex_score = w_arm * f_arm + w_gap * f_gap + w_div * f_div + w_fam * f_fam
```

with `f_arm = min(1, arm_len_min / arm_ref)` (longer arms, better duplex),
`f_gap = 1 / (1 + gap_bp / gap_half)` (closer, better),
`f_div = 1 - mean_divergence/100` (less diverged, better complementarity),
`f_fam = 1` if same family else `0.5`.
Weights sum to 1 and are configurable; defaults `0.35, 0.30, 0.25, 0.10`.

This is **not** a thermodynamic folding calculation and the documentation says so
plainly. It is an ordering heuristic over candidate pairs. Where a true free
energy is required, the pair coordinates are emitted so that `RNAduplex`,
`einverted` or `dsRNAscan` can be run on them; `dormiTE` deliberately does not
reimplement those. A validation test checks rank concordance against the published
IR-*Alu* biology (§5.3) rather than asserting the score is a physical quantity.

### 3.3 Exon-overlap flagging (`dormite.quant`)

MAJEC reported that TE-only locus quantifiers attribute a large share of TE
signal to the small minority of loci overlapping gene exons. `dormiTE` does not
fix this — it **exposes** it. Every TE locus is annotated with
`exon_overlap_bp` and `exon_overlap_frac` against the supplied GTF, and
`dormite quant --flag-exonic` partitions the count table accordingly, so any
downstream result can be recomputed with exon-overlapping loci excluded. Reporting
both is mandatory in the generated report: a TE result that evaporates when
exonic loci are dropped was a gene result.

### 3.4 Scoring (`dormite.scoring`)

All scores are **rank-based within sample** (a mean of per-sample ranks of the
signature features, scaled to `[0,1]`), which is robust to library size and to
the sequencing-depth confound that plagues repeat quantification. Three scores:

- **`dormancy_score`** — G0 arrest, scored as
  `mean(rank(arrest markers)) - mean(rank(proliferation markers))`, so positive
  means arrested. The built-in marker sets are curated canonical cell-cycle and
  arrest genes chosen so that every member is individually defensible; they are
  **not** a published multi-gene classifier, and in particular not the 139-gene
  G0-arrest signature from the quiescence literature. Supply that signature
  through `signature_score` or the CLI's `--signatures` for real work. The
  provenance note in `src/dormite/scoring.py` says the same thing at the point of
  use.
- **`ir_dsrna_load`** — `duplex_score`-weighted expression of TE loci belonging to
  IR pairs, divided by total TE expression. A *fraction*, not a magnitude, so it
  separates "more immunogenic TE output" from "more TE output".
- **`adar_buffer`** — expression of the editing/decay machinery (*ADAR*, *XRN1*)
  relative to the sensors (*IFIH1*, *DDX58*), the axis that decides whether an
  IR-dsRNA burden is tolerated or converted into interferon.

Each score ships with a **permutation null**: the same statistic computed on
size- and expression-matched random feature sets, giving an empirical p-value.
A score without its null is not reported.

### 3.5 Survival (`dormite.survival`)

Cox proportional hazards by Efron-corrected partial likelihood (ties are not
rare in registry follow-up and Breslow is biased when they are), Newton–Raphson
on the exact gradient and Hessian. Kaplan–Meier with Greenwood variance and
log-rank test. A Schoenfeld-residual proportional-hazards check runs
automatically and the report refuses to present a hazard ratio whose PH test
fails without a printed warning.

---

## 4. Module layout

```
src/dormite/
  __init__.py        version, public API
  schemas.py         the five data contracts + validate()
  annotation.py      RepeatMasker .out and GTF parsers, interval indexing
  irpairs.py         §3.1, §3.2
  quant.py           quantifier readers, canonicalisation, exon partitioning
  scoring.py         §3.4
  de.py              differential expression over the joint gene+TE space
  survival.py        §3.5
  cli.py             argparse entry points, one per stage, each writing provenance
scripts/
  fetch_data.py      the only networked stage; writes data/manifest.json
  build_report.py    assembles a run directory into one markdown summary
  smoke_test.sh      drives all six subcommands end to end on the fixtures
  init_repo.sh       one-time git setup
workflow/Snakefile   fetch -> annotate -> irpairs -> quant -> score -> de -> [survival -> report]
```

Report assembly is `scripts/build_report.py`, not a package module and not a
subcommand: it reads a results directory and is useful without the package
installed.

CLI surface, as implemented:

```
dormite annotate  --rm-out <rm.out.gz> [--gtf <gtf.gz>] [--chroms ...]
                  [--chrom-map <json>] [--min-length N] --out <te_loci>
dormite irpairs   --te-loci <...> [--family Alu ...] [--max-gap N]
                  [--min-arm-len N] [--max-partners N] [--allow-mixed-family]
                  [--transcripts <...> --exons <...> --three-utr <...>] --out <pairs>
dormite quant     --input <...> --format telescope_matrix|telescope_report|
                  tetranscripts|telocal|majec|squire [--min-count N]
                  [--min-samples N] [--te-loci <...> --flag-exonic
                  [--max-exon-frac F]] --out <counts>
dormite score     --counts <...> [--ir-pairs <...>] [--id-map <json>]
                  [--signatures <json|tsv>] [--permutations N] --out <scores>
dormite de        --counts <...> --samples <...> [--condition-col C]
                  --reference <level> --test <level> [--normalise-on gene]
                  [--export-deseq2 <dir>] --out <de>
dormite survival  --scores <...> --clinical <...> [--covariates ...]
                  [--time-col C] [--event-col C] [--ties efron|breslow] --out <cox>
```

`--exons` takes the exon table that `annotate --gtf` writes, never the TE locus
table. Passing the locus table makes every element "touch an exon", which
silently prevents `shared_intron` from ever being assigned. The workflow and the
README both got this wrong at one point and the smoke test did not catch it,
because the smoke test happened to be correct; `tests/test_cli.py` now covers it.

---

## 5. Validation strategy

This is the section that decides whether the project is credible. Five layers,
in increasing order of how much they can embarrass us.

### 5.1 Unit and property tests
Every algorithm has unit tests on hand-computed cases. The IR-pair sweep is
additionally checked with **property-based tests** (Hypothesis): for randomly
generated locus sets, the sweep's output must equal a brute-force `O(n²)`
reference implementation. This is the single most important test in the suite —
it is where an off-by-one in the window would otherwise survive.

### 5.2 Synthetic ground truth
Loci are planted with known inverted pairs at known gaps; the pipeline must
recover exactly those pairs and no others, and `duplex_score` must be monotone
in gap and arm length.

### 5.3 Reproduction of published results on real, independent data
- **GSE231776** (human fibroblast stepwise transformation; depositor-supplied
  Telescope locus-level and TEtranscripts gene+TE matrices): the pipeline must
  recover the published direction — TE expression rises through transformation.
- **Exon-overlap artefact**: using the real NCBI GRCh38.p14 GTF, quantify what
  share of locus-level TE signal in that real Telescope output falls on
  exon-overlapping loci, as an independent check of the concern MAJEC raised.

### 5.4 Falsifiable biological prediction
If the IR-*Alu* annotation carries real information, then perturbations known to
release *Alu*-derived dsRNA in breast cancer cells must preferentially affect
IR-pair-bearing transcripts and induce interferon-stimulated genes. GSE100451
(HNRNPC knockdown in MCF7 and T47D, cytoplasmic RNA, reported to accumulate
*Alu*-enriched dsRNA with a RIG-I response) is a test the annotation can fail.
**It is recorded as a prediction here, before the result is known.**

### 5.5 Clinical association
G0 and IR-dsRNA scores are taken into a public breast cancer cohort with
follow-up, and tested against event-free survival with the model of §3.5.

**Negative results are reported.** If the dormancy–IR-dsRNA association is absent,
the repository says so, in the README, with the figure that shows it. A pipeline
that can only produce the hoped-for answer is not evidence of anything.

---

## 6. Reproducibility and engineering

- Python ≥3.11, typed throughout, `mypy --strict` on `src/`.
- `ruff` for lint and format; both enforced in CI.
- `pytest` with coverage gate; CI fails under threshold.
- Pinned dependency lockfile; `pip install -e .` for development.
- Every acquired file recorded in `data/manifest.json` with URL, size, SHA-256,
  and retrieval timestamp.
- Every run writes `provenance.json`: package version, git commit, parameters,
  input checksums, seeds.
- Apache-2.0, `CITATION.cff`, and a `CHANGELOG.md`.

---

## 7. Mapping to the advertised project aims

Three statuses are used, and they mean different things. **Demonstrated** — run on
real public data, with the numbers in `docs/RESULTS.md`. **Implemented and
tested** — unit-tested and exercised end to end by the CLI on bundled fixtures,
but not yet run on real data of this kind. **Out of scope** — not attempted.

| Advertised aim | dormiTE component | Status |
|---|---|---|
| **Aim 1** — characterise TE expression and associated genetic programs in breast cancer DTCs by re-analysing existing scRNA-seq from bone marrow | `quant` (locus-level readers, exon flagging), `de` over the joint gene+TE space | **Demonstrated** for TE and gene expression on real public bulk RNA-seq (GSE231776). The single-cell entry point consumes Stellarscope or scTE output through the same canonical schema but is **implemented and tested** only; no scRNA-seq has been run. |
| **Aim 1** — the "associated genetic programs" half | `scoring.dormancy_score`, `scoring.permutation_pvalue` | **Demonstrated** on 3,273 real patients (SCAN-B, `RESULTS.md` §4): the arrest score orders correctly by grade, Ki67 and PAM50 subtype. The built-in marker sets remain curated canonical markers, not a published classifier. |
| **Aim 2** — transcripts likely to form immunogenic dsRNA | `annotation`, `irpairs`, `scoring.ir_dsrna_load` | **Demonstrated** for the annotation half: a genome-wide inverted-repeat catalogue built from real GRCh38.p14 RepeatMasker annotation, with transcript context. `ir_dsrna_load` itself is **implemented and tested** only — joining it to expression needs locus coordinates the public count matrix does not carry (`RESULTS.md` §4). |
| **Aim 2** — novel isoforms and alternative promoters from long reads | — | **Out of scope.** Needs the lab's own nanopore libraries. |
| **Aim 3** — prognostic significance in public bulk breast cancer RNA-seq, by event-free survival | `scoring`, `survival` | **Demonstrated for the machinery, null for the biology.** Run on SCAN-B (`RESULTS.md` §4): 3,273 patients, 336 deaths, Cox agreeing with `lifelines` to 1.4e-06 on real data. The arrest score is strongly prognostic alone (HR 0.73 per SD) and null after adjustment (HR 0.97, p = 0.74); the dsRNA-axis scores are null throughout. The cohort provides **overall** survival and **gene-level** expression, so the event-free-survival-plus-TE analysis the aim describes is still **not possible on public data**. |

**Honest gaps, restated so they cannot be missed.** No *transposable element*
survival result in this repository rests on real data; §4 tests gene-level
scores against overall survival, which is a different claim. Aim 2's
isoform-discovery half is not attempted. Aim 1's DTC half needs the AllClear
bone marrow scRNA-seq, and Aim 3 needs a breast cancer cohort carrying both
event-free survival and locus-resolved TE quantification — a combination that is
not public in the form this analysis requires.

What the repository does demonstrate is that the analytical machinery for all
three aims is built, tested against external references, and already producing
correct results on the public data that does exist.
