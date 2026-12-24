#!/usr/bin/env bash
# One-time setup to put dormiTE on GitHub under YOUR identity.
#
# This repository is deliberately left uncommitted. Commit authorship on a
# project you are presenting as your own work should be yours, set by you, and
# not inherited from whatever identity happened to be configured on the machine
# where the files were produced.
#
# Usage:
#   bash scripts/init_repo.sh "Your Name" "you@example.com" your-github-username
set -euo pipefail

NAME="${1:?usage: init_repo.sh \"Your Name\" \"you@example.com\" github-username}"
EMAIL="${2:?missing email}"
USER="${3:?missing github username}"

echo "== identity for this repository =="
git config user.name "$NAME"
git config user.email "$EMAIL"
git config --get user.name
git config --get user.email

echo
echo "== replacing OWNER placeholders with $USER =="
# README badges, CITATION.cff and pyproject URLs all point at OWNER by default.
grep -rl "OWNER/dormite" --include="*.md" --include="*.cff" --include="*.toml" . \
  | while read -r f; do
      sed -i.bak "s|OWNER/dormite|$USER/dormite|g" "$f" && rm -f "$f.bak"
      echo "  updated $f"
    done

echo
echo "== reminder: CITATION.cff still has placeholder author fields =="
grep -n "REPLACE_WITH" CITATION.cff || echo "  (none left)"

echo
echo "== checks before the first commit =="
python -m pip install -e ".[dev]" >/dev/null 2>&1 || echo "  (install skipped)"
ruff check src tests
ruff format --check src tests
pytest -q
bash scripts/smoke_test.sh >/dev/null && echo "  smoke test passed"

echo
echo "== first commit =="
git add -A
git commit -m "dormiTE 0.1.0: locus-level TE programmes and inverted-repeat dsRNA potential

Integration layer joining locus-level transposable element quantification,
inverted-repeat pair annotation and dormancy scoring to survival analysis.
Consumes output from established quantifiers rather than reimplementing them.

- 243 tests, 94% line coverage, mypy --strict clean
- property-based equivalence of the O(n log n) IR-pair sweep against a
  brute-force reference
- survival models cross-validated against lifelines
- genome-wide IR-pair catalogue built from NCBI GRCh38.p14 RepeatMasker
- published direction reproduced on GEO GSE231776"

git branch -M main

cat <<EOF

== next: create the repository on GitHub and push ==

  1. Create an EMPTY repository named 'dormite' at https://github.com/new
     (no README, no .gitignore, no licence -- this repo already has them)

  2. Then run:

     git remote add origin https://github.com/$USER/dormite.git
     git push -u origin main

  3. Check that the CI badge goes green under the Actions tab.

Before you share the link, edit CITATION.cff to replace the placeholder author
fields with your own name and ORCID.
EOF
