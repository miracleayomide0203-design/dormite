# Applying dormiTE to new data

Three recipes, for the three kinds of data this package was designed around.
Each says what dormiTE needs, what it does **not** do, and where the joins
usually fail.

Throughout: build the annotation once per genome build and reuse it. It does not
depend on your samples.

```bash
python scripts/fetch_data.py                       # ~250 MB, one time
dormite annotate --rm-out data/rm.out.gz --gtf data/genomic.gtf.gz \
                 --chrom-map data/chrom_map.json --out te_loci.tsv.gz
dormite irpairs  --te-loci te_loci.tsv.gz --family Alu \
                 --transcripts transcripts.tsv.gz --exons exons.tsv.gz \
                 --three-utr three_utr.tsv.gz --out ir_pairs.tsv.gz
```

On a 2-core machine that is about 30 s to parse and 2 min for the annotated
genome-wide IR-*Alu* catalogue, at ~5.4 GB peak memory.

---

## 1. Bulk RNA-seq, locus-level TE quantification

**What you run first, outside dormiTE.** Align with a splice-aware aligner
retaining multi-mappers (STAR with `--outFilterMultimapNmax 100` or higher), then
quantify with one of TEtranscripts/TElocal, SQuIRE, Telescope or MAJEC. dormiTE
does not quantify; it reads what these produce.

**Then:**

```bash
dormite quant --input counts.txt.gz --format telocal --min-count 10 --out counts.tsv.gz
dormite de    --counts counts.tsv.gz --samples samples.tsv \
              --reference control --test treated --normalise-on gene --out de.tsv.gz
```

**The two things that go wrong here.**

*Normalisation.* Leave `--normalise-on gene`. Size factors estimated on TE
features are estimated from a set whose total is the quantity under study, so a
genuine global TE increase is divided straight back out. If your table has fewer
than ten gene features the CLI falls back to all features and says so in its
output — read that line.

*Exon overlap.* Locus-level TE quantifiers that model TE features without the
competing gene annotation push a large share of TE signal onto the ~3% of loci
that sit inside exons. Recompute any locus-level result with those loci removed
before you believe it:

```python
from dormite.annotation import annotate_exon_overlap, build_gene_models, read_gtf
from dormite.quant import partition_by_exon_overlap

models = build_gene_models(read_gtf("data/genomic.gtf.gz"))
loci   = annotate_exon_overlap(te_loci, models.exons)
parts  = partition_by_exon_overlap(counts, loci)
# rerun the analysis on parts["clean"] and compare
```

If the result disappears, it was a gene result wearing a TE label.

---

## 2. Single-cell RNA-seq (the DTC case)

**What you run first.** Stellarscope for locus-level TE assignment in single
cells, or scTE for subfamily level. Both resolve multi-mapping reads by EM, which
is the step that matters and the step a gene-centric pipeline skips entirely.

**Then** aggregate to pseudobulk per cell group before using dormiTE's
differential expression and scoring. This is a recommendation, not a limitation
of the package: per-cell TE counts are sparse enough that a per-cell
negative-binomial fit is mostly fitting zeros, and pseudobulk by sample-within-
group is the approach that survives review.

```python
import pandas as pd
# counts: canonical long table with one sample_id per cell
pseudobulk = (counts.merge(cell_meta, on="sample_id")
                    .groupby(["feature_id", "feature_type", "group"], observed=True)["count"]
                    .sum().reset_index().rename(columns={"group": "sample_id"}))
```

**For a DTC study specifically**, the comparison that matters is dormant versus
cycling tumour cells, which means you need the arrest call before the TE
analysis. Score it with a published G0-arrest signature rather than the built-in
markers:

```bash
dormite score --counts pseudobulk.tsv.gz --signatures g0_signature.json \
              --permutations 1000 --out scores.tsv
```

`g0_signature.json` is `{"up": [...], "down": [...]}`. The permutation null is
not optional: over 20,000 features, the mean rank of an arbitrary 139-gene set is
rarely 0.5, and a score without its null cannot be interpreted.

---

## 3. Joining expression to the inverted-repeat catalogue

This is where most attempts fail, and the failure is silent unless you force it
not to be.

Quantifiers name loci with their own conventions: Telescope uses cytoband strings
(`L1FLnI_10p11.22u`), SQuIRE uses coordinates, MAJEC uses the RepeatMasker
record. None of these match dormiTE's `te_id` by text, and **identifier text
cannot be guessed**. You need the coordinates the quantifier actually used, which
come from its annotation file, not from the count matrix.

```python
from dormite.scoring import crosswalk_by_overlap, ir_dsrna_load

# quant_loci: feature_id, chrom, start, end -- from the quantifier's own annotation
id_map = crosswalk_by_overlap(quant_loci, te_loci, min_reciprocal_frac=0.5)
print(f"{len(id_map)} of {len(quant_loci)} loci mapped")

load = ir_dsrna_load(counts, ir_pairs, id_map=id_map)
```

`ir_dsrna_load` raises on a total mismatch rather than returning zero, because a
silent zero here looks exactly like a real biological finding. If the mapped
fraction is low, check that both sides use the same genome build before anything
else.

**Interpret `ir_dsrna_load` together with `adar_buffer_score`, never alone.** A
high IR-dsRNA load in a cell with abundant ADAR and XRN1 is a burden that is
being defused; the same load without that machinery is a cell primed for
interferon. They are different biology and the ratio alone does not distinguish
them.

---

## 4. Survival

```bash
dormite survival --scores scores.tsv --clinical clinical.tsv \
                 --covariates dormancy_score ir_dsrna_load \
                 --time-col efs_months --event-col efs_event --out cox.tsv
```

`clinical.tsv` needs `sample_id`, a time column and a 0/1 event column.

**Read the proportional-hazards check the command prints.** For a dormancy
biomarker it is not a formality: late relapse *is* a time-varying hazard, and a
marker of dormancy may act only after several years. If the Schoenfeld test is
significant, the single hazard ratio is an average over follow-up and should be
reported as one, or the model stratified by follow-up period.

With fewer than about 20 samples the command warns; with fewer than ten events
per covariate, treat any hazard ratio as a direction rather than an estimate.

---

## 5. What to do before publishing anything

1. Re-run the locus-level analysis without exon-overlapping loci (§1).
2. Replace the built-in dormancy markers with a published signature (§2).
3. Export to DESeq2 or edgeR and confirm the differential expression there —
   `dormite de --export-deseq2 <dir>` writes the matrix and column data. The
   bundled GLM exists so the pipeline is self-contained and testable, not to
   carry a published result.
4. Check `provenance_*.json` in the results directory records the inputs you
   think it does.
