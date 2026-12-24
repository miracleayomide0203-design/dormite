#!/usr/bin/env bash
# End-to-end CLI check on the bundled toy fixtures.
#
# This runs in CI on every push. It is deliberately not a unit test: it exercises
# the actual command-line surface, the file formats written between stages, and
# the provenance records, which unit tests do not touch. A refactor that keeps
# every function correct but breaks the wiring between stages fails here.
set -euo pipefail

FIXTURES="tests/fixtures"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

echo "== dormite version =="
dormite --version

echo
echo "== 1. annotate: RepeatMasker + GTF -> TE locus table =="
dormite annotate \
  --rm-out "$FIXTURES/toy.rm.out" \
  --gtf "$FIXTURES/toy.gtf" \
  --out "$OUT/te_loci.tsv.gz"

echo
echo "== 2. irpairs: inverted-repeat pairs with transcript context =="
dormite irpairs \
  --te-loci "$OUT/te_loci.tsv.gz" \
  --family Alu \
  --transcripts "$OUT/transcripts.tsv.gz" \
  --exons "$OUT/exons.tsv.gz" \
  --three-utr "$OUT/three_utr.tsv.gz" \
  --out "$OUT/ir_pairs.tsv.gz"

echo
echo "== 3. quant: quantifier output -> canonical count table, with exon partition =="
dormite quant \
  --input "$FIXTURES/toy_counts.tsv" \
  --format tetranscripts \
  --te-loci "$OUT/te_loci.tsv.gz" \
  --flag-exonic \
  --out "$OUT/counts.tsv.gz"

for part in clean exonic unannotated; do
  test -s "$OUT/counts.$part.tsv.gz" || { echo "MISSING partition: $part"; exit 1; }
done
echo "  exon-overlap partitions written: clean, exonic, unannotated"

echo
echo "== 4. score: dormancy and ADAR buffering =="
dormite score \
  --counts "$OUT/counts.tsv.gz" \
  --out "$OUT/scores.tsv"

echo
echo "== 5. de: differential expression over genes and TEs jointly =="
dormite de \
  --counts "$OUT/counts.tsv.gz" \
  --samples "$FIXTURES/toy_samples.tsv" \
  --reference ctrl --test treat \
  --out "$OUT/de.tsv.gz"

echo
echo "== 6. survival: Cox and Kaplan-Meier =="
dormite survival \
  --scores "$OUT/scores.tsv" \
  --clinical "$FIXTURES/toy_clinical.tsv" \
  --covariates dormancy_score \
  --out "$OUT/cox.tsv"

echo
echo "== outputs =="
ls -1 "$OUT"

echo
echo "== provenance records written =="
for f in "$OUT"/provenance_*.json; do
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"  {d['stage']:<9} dormite {d['dormite_version']}  {len(d['inputs'])} input(s) checksummed\")" "$f"
done

echo
echo "SMOKE TEST PASSED"
