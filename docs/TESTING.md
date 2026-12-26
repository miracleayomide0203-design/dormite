# Testing dormiTE

## The 30-second check

```bash
pip install -e ".[dev]"
pytest -q
```

265 tests, about 10 seconds. If that passes, the package works.

Six of them cross-check the survival module against `lifelines` and skip if it
is absent; it ships in the `dev` extras, so `pip install -e ".[dev]"` runs the
full set. The other 26 survival tests run either way.

## The full gate, the same one CI runs

```bash
ruff check src tests          # lint
ruff format --check src tests # formatting
mypy                          # strict type check
pytest -q --cov=dormite       # tests + coverage (93%)
bash scripts/smoke_test.sh    # all six CLI stages end to end
```

## What each layer actually proves

| Layer | File | What it would catch |
|---|---|---|
| Property-based equivalence | `tests/test_irpairs.py` | An off-by-one in either binary search of the windowed sweep. Hypothesis generates adversarial locus layouts and asserts the O(n log n) sweep returns **exactly** what a brute-force O(n²) reference returns. |
| Interval-index equivalence | `tests/test_annotation.py` | A nested interval missed by the index — the classic failure of a binary search on starts alone. |
| Coordinate conversion | `tests/test_annotation.py` | RepeatMasker 1-based inclusive mis-converted to 0-based half-open. Everything in the package is wrong by one if this breaks, and nothing else would notice. |
| External cross-validation | `tests/test_survival.py` | A wrong Efron tie correction, variance estimator or log-rank statistic. Checked against `lifelines`, plus the library-independent test that the score function vanishes at the fitted optimum. |
| Simulation ground truth | `tests/test_de.py` | A differential-expression method that does not recover known fold changes or control FDR under the null. |
| Schema contracts | `tests/test_schemas.py` | Malformed input silently coerced instead of raising. |
| CLI regressions | `tests/test_cli.py` | The specific bugs listed in `CHANGELOG.md` under "Fixed before first release", including `--exons` being handed the wrong file. |
| End to end | `scripts/smoke_test.sh` | A refactor that keeps every function correct but breaks the wiring between stages. |

## Testing on real data

```bash
python scripts/fetch_data.py                      # ~250 MB from NCBI and GEO
snakemake --cores 4 --configfile config/config.yaml
```

Expect roughly 30 s to parse 5.75 M RepeatMasker records and 2 min for the
annotated genome-wide IR-*Alu* catalogue, at about 5.4 GB peak memory. The
numbers it should produce are in `docs/RESULTS.md`; compare them.

For a fast trial, set `chroms: [chr21]` in the config — that runs in seconds.

## Convincing yourself it is correct

Running a green test suite proves little on its own. Break things on purpose and
watch the right test fail:

```bash
# 1. Coordinate conversion: change `end0 = end1` to `end0 = end1 - 1`
#    in src/dormite/annotation.py
pytest tests/test_annotation.py -q
# expect: test_coordinates_convert_to_zero_based_half_open fails

# 2. Inverted-repeat logic: change `strand[j] != strand[i]`
#    to `==` in src/dormite/irpairs.py
pytest tests/test_irpairs.py -q
# expect: the property-based equivalence test fails with a counterexample

# 3. Normalisation: change the default `normalise_on="gene"`
#    to "te_locus" in src/dormite/de.py
pytest tests/test_de.py -q
# expect: the gene-restricted normalisation test fails

# 4. Tie handling: change the Cox default to "breslow"
pytest tests/test_survival.py -q
# expect: the lifelines agreement test fails
```

Restore each change with `git checkout src/` before the next one.

If a test fails and you did not break anything, read the failure before
assuming the test is wrong — four real bugs in this package were found that way,
and all four produced a plausible wrong answer rather than a crash.
