# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Because the five table schemas in `src/dormite/schemas.py` are the public API,
any change to one of them is a breaking change and bumps the major version.

## [0.2.1] - 2026-12-26

### Fixed

- **The survival tests skipped silently on a fresh clone.** `lifelines` was used
  as a cross-validation reference but was never declared as a dependency, and
  the `importorskip` guarding it sat at module level. A clean
  `pip install -e ".[dev]"` therefore skipped the *entire* survival module - all
  32 tests, including the ones needing no reference at all - and reported a
  green suite that had never exercised Cox, Kaplan-Meier, the log-rank test or
  Schoenfeld residuals. Found by cloning the published repository and running
  its own documented install.

  `lifelines>=0.27` is now in the `dev` extras, and the skip is scoped to the
  six tests that actually compare against it. Without the reference the module
  now runs 26 tests instead of 0; with the dev extras it runs 32.
- CI installed `lifelines` by a separate ad-hoc step, so CI and a reader's
  install disagreed about what the suite covered. The extras are now the single
  source of truth and the ad-hoc step is gone.
- Test counts in `README.md` and `docs/TESTING.md` said 251; the suite is 265.

## [0.2.0] - 2026-12-24

The survival stage, run on a real patient cohort for the first time.

### Added

- **SCAN-B survival analysis** (`scripts/fetch_scanb.py`,
  `scripts/survival_scanb.py`, `scripts/figure_survival.py`). Dormancy,
  ADAR-buffering and interferon scores tested against overall survival in GEO
  `GSE96058`: 3,273 patients, 336 deaths. The analysis is pre-specified, the
  three adjusted models are the primary tests, and the result is reported as the
  null it is. See `docs/RESULTS.md` §4.
- **Scoring from normalised expression.** `scoring` now accepts a wide
  features-by-samples matrix of continuous values in addition to the canonical
  long count table. Public cohorts distribute log2 FPKM, TPM or intensities
  rather than raw counts, and the rank-based scores are well defined on any
  monotone measure; requiring integer counts made the scoring modules unusable
  on exactly the datasets that carry clinical outcome. Six tests cover negative
  values, monotone-rescaling invariance, agreement with the equivalent long
  table, and rejection of non-numeric input.
- `docs/figures/survival_scanb.png` — Kaplan–Meier by arrest-score tertile, and
  a forest plot of every score before and after adjustment.

### Changed

- `docs/ARCHITECTURE.md` §7 — Aim 1's "associated genetic programs" half and
  Aim 3 move from *implemented and tested* to *demonstrated*, with the standing
  caveat that the event-free-survival-plus-TE analysis the aim describes is
  still not possible on public data.
- `docs/RESULTS.md` — former §4 (limitations) renumbered to §5.

### Fixed

- `scripts/survival_scanb.py` selected the models for multiplicity correction
  with `str.endswith("adjusted")`, which also matches `"unadjusted"`; all six
  models were being corrected instead of the three pre-specified ones. The
  models now carry an explicit flag, asserted to select exactly three.
- The same script exponentiated `CoxResult.confidence_interval()`, which is
  already on the hazard-ratio scale, producing intervals that did not contain
  their own point estimates. A guard now raises if a hazard ratio falls outside
  its interval.

## [0.1.0] - 2026-12-19

First release.

### Added

- **`schemas`** — five validated data contracts (`TeLocusTable`, `IrPairTable`,
  `CountTable`, `SampleTable`, `ScoreTable`). Validation reports every problem
  found, not just the first.
- **`annotation`** — RepeatMasker `.out` and GTF parsers, converting 1-based
  inclusive coordinates to 0-based half-open in exactly one place. Transcript
  models with derived 3′ UTRs, and an interval index correct for nested
  intervals.
- **`irpairs`** — `O(n log n)` windowed sweep for inverted-repeat element pairs,
  checked against a brute-force reference by property-based tests; a documented
  monotone `duplex_score`; transcript-context classification; per-element degree
  bounded by greedy b-matching.
- **`quant`** — readers for Telescope (matrix and native report), TEtranscripts,
  TElocal, MAJEC and SQuIRE output, canonicalised to one long-format table.
  Exon-overlap partitioning so a locus-level TE result can be rechecked without
  exon-overlapping loci.
- **`scoring`** — rank-based dormancy, IR-dsRNA load and ADAR-buffering scores,
  each with an expression-matched permutation null; coordinate crosswalk between
  quantifier locus names and annotation identifiers.
- **`de`** — negative-binomial GLM over the joint gene and TE feature space, with
  median-of-ratios size factors estimated on genes rather than TEs.
- **`survival`** — Cox proportional hazards with Efron tie handling,
  Kaplan–Meier with Greenwood variance, multi-group log-rank, and a scaled
  Schoenfeld proportional-hazards diagnostic.
- **`cli`** — six subcommands, each writing a provenance record with the package
  version, parameters and SHA-256 of every input.
- Snakemake workflow, data-acquisition script with a committed manifest, and a
  report builder.
- 251 tests at 93% line coverage, including property-based equivalence tests,
  simulation-based differential-expression validation, and cross-validation of
  the survival models against `lifelines`.

### Fixed before first release

Found by an adversarial review of the repository against its own documentation,
and by the test suite during development. Recorded because each one is the kind
that produces a plausible wrong answer rather than a crash.

- **`--exons` was given the TE locus table** in both the Snakemake workflow and
  the README quick start. Every element then "touches an exon", so
  `shared_intron` could never be assigned and intronic pairs were silently
  relabelled. The smoke test happened to pass the right file, which is why
  nothing caught it; `tests/test_cli.py` now asserts the difference.
- **`--flag-exonic` was documented in three places but did not exist.** It is
  now implemented, writes clean/exonic/unannotated partitions, reports the share
  of TE signal on exon-overlapping loci, and is covered by the smoke test.
- **The documented reproduction command could not finish.** The default target
  required a clinical table that no public dataset here supplies. Survival and
  reporting are now opt-in, the sample table is committed, and `chroms` names
  the 24 assembled chromosomes instead of defaulting to every contig.
- **`shared_3utr` accepted elements covered by different transcripts' UTRs.**
  Only a pair inside one transcript's UTR can fold back within one RNA
  molecule; a refinement pass now enforces that, which demoted 215 genome-wide
  candidates and moved the reported gene count from 1,321 to 1,284.
- **The partner cap did not bound anything in a star topology.** Replaced with
  greedy b-matching, which delivers the per-element degree bound the parameter
  advertises.
- **Kaplan–Meier intervals returned NaN silently** where they are not estimable.
  They are now explicitly NaN with the reason documented, rather than being
  filled with fabricated bounds.
- **HGNC gene symbols were classified as TE loci**, so any signature score on a
  symbol-keyed matrix failed with "none of the requested features are present".
- **Provenance writing crashed** on the argparse callback in `vars(args)`.

### Known limitations

See `README.md` and `docs/RESULTS.md` §4. In brief: the IR pair catalogue is
annotation rather than expression; `duplex_score` is a ranking heuristic and not
a free energy; the built-in dormancy marker sets are curated canonical markers
and not a published classifier; the bundled GLM is for pipeline
self-containment, with DESeq2 export provided for publication work; long-read
isoform discovery is out of scope.
