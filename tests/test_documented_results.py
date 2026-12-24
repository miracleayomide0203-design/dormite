"""The numbers quoted in the docs must match the committed results file.

This test exists because documentation drift has already happened in this
repository: README and RESULTS once disagreed about *Alu* pairs per element
because one was updated and the other was not. A prose number that no longer
matches the data it describes is indistinguishable, to a reader, from a
fabricated one.

Only the SCAN-B survival numbers are covered here, because those are the ones
with a machine-readable source of truth committed alongside them
(``results/scanb_survival.json``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "results" / "scanb_survival.json"


@pytest.fixture(scope="module")
def results() -> dict:
    if not RESULTS_JSON.exists():  # pragma: no cover - only when results are absent
        pytest.skip(f"{RESULTS_JSON.name} not present; run scripts/survival_scanb.py")
    return json.loads(RESULTS_JSON.read_text())


@pytest.fixture(scope="module")
def docs() -> dict[str, str]:
    return {
        "README.md": (ROOT / "README.md").read_text(),
        "docs/RESULTS.md": (ROOT / "docs" / "RESULTS.md").read_text(),
        "docs/ARCHITECTURE.md": (ROOT / "docs" / "ARCHITECTURE.md").read_text(),
    }


def _model(results: dict, name: str) -> dict:
    return next(r for r in results["cox"] if r["model"] == name)


def test_cohort_size_is_quoted_consistently(results: dict, docs: dict[str, str]) -> None:
    patients = f"{results['cohort']['patients']:,}"
    deaths = str(results["cohort"]["deaths"])
    for where in ("README.md", "docs/RESULTS.md"):
        assert patients in docs[where], f"{where} does not quote {patients} patients"
        assert deaths in docs[where], f"{where} does not quote {deaths} deaths"


def test_median_followup_is_quoted_consistently(results: dict, docs: dict[str, str]) -> None:
    median = f"{results['cohort']['median_followup_years']:.2f}"
    for where in ("README.md", "docs/RESULTS.md"):
        assert median in docs[where], f"{where} does not quote {median} years median follow-up"


@pytest.mark.parametrize(
    "model",
    ["dormancy unadjusted", "dormancy adjusted"],
)
def test_headline_hazard_ratios_match_the_results_file(
    results: dict, docs: dict[str, str], model: str
) -> None:
    hr = f"{_model(results, model)['hazard_ratio']:.3f}"
    for where in ("README.md", "docs/RESULTS.md"):
        assert hr in docs[where], f"{where} does not quote the {model} hazard ratio {hr}"


def test_every_hazard_ratio_in_the_results_table_appears_in_results_md(
    results: dict, docs: dict[str, str]
) -> None:
    text = docs["docs/RESULTS.md"]
    missing = [r["model"] for r in results["cox"] if f"{r['hazard_ratio']:.3f}" not in text]
    assert not missing, f"RESULTS.md omits hazard ratios for: {missing}"


def test_confidence_intervals_contain_their_point_estimates(results: dict) -> None:
    """A guard against the interval being reported on the wrong scale."""
    for r in results["cox"] + [results["interaction"]]:
        assert r["ci_low"] <= r["hazard_ratio"] <= r["ci_high"], (
            f"{r['model']}: hazard ratio {r['hazard_ratio']} outside "
            f"({r['ci_low']}, {r['ci_high']})"
        )


def test_multiplicity_correction_covers_exactly_the_primary_tests(results: dict) -> None:
    """'unadjusted' ends with 'adjusted'; selecting by name silently corrects all six."""
    corrected = [
        r for r in results["cox"] if r.get("p_bh") is not None and not math.isnan(float(r["p_bh"]))
    ]
    assert len(corrected) == 3, f"expected 3 corrected tests, found {len(corrected)}"
    assert all(r["adjusted"] for r in corrected)
    for r in corrected:
        assert r["p_bh"] >= r["p"], "BH-adjusted p cannot be smaller than the raw p"
