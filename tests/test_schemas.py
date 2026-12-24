"""Tests for the data contracts.

These are the error paths. A schema that only works on valid input is decoration;
the value is in what it refuses, and in whether the message tells the user how to
fix it. Every test here asserts on the message as well as the failure, because a
validation error nobody can act on is barely better than silence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dormite.schemas import (
    COUNT_TABLE,
    IR_PAIR_TABLE,
    SCORE_TABLE,
    TE_LOCUS_TABLE,
    ColumnSpec,
    SchemaError,
    TableSchema,
    validate,
)


def valid_loci() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "te_id": ["a", "b"],
            "chrom": ["chr1", "chr1"],
            "start": [100, 500],
            "end": [400, 800],
            "strand": ["+", "-"],
            "repeat_name": ["AluSx1", "AluJb"],
            "repeat_class": ["SINE", "SINE"],
            "repeat_family": ["Alu", "Alu"],
            "divergence_pct": [5.0, 8.0],
            "length": [300, 300],
        }
    )
    df["strand"] = pd.Categorical(df["strand"], categories=["+", "-"])
    return df


# ---------------------------------------------------------------- happy path


def test_valid_table_passes_and_is_returned_unchanged() -> None:
    df = valid_loci()
    out = TE_LOCUS_TABLE.validate(df)
    pd.testing.assert_frame_equal(df, out)


def test_validate_function_matches_method() -> None:
    df = valid_loci()
    pd.testing.assert_frame_equal(validate(df, TE_LOCUS_TABLE), TE_LOCUS_TABLE.validate(df))


def test_extra_columns_allowed_by_default() -> None:
    df = valid_loci().assign(extra=1)
    TE_LOCUS_TABLE.validate(df)


def test_extra_columns_rejected_when_asked() -> None:
    df = valid_loci().assign(extra=1)
    with pytest.raises(SchemaError, match="unexpected column"):
        TE_LOCUS_TABLE.validate(df, allow_extra=False)


def test_column_names_property() -> None:
    assert "te_id" in TE_LOCUS_TABLE.column_names
    assert len(TE_LOCUS_TABLE.column_names) == 10


# -------------------------------------------------------------- error paths


def test_missing_column_is_reported_by_name() -> None:
    df = valid_loci().drop(columns=["strand"])
    with pytest.raises(SchemaError, match=r"missing required column\(s\) \['strand'\]"):
        TE_LOCUS_TABLE.validate(df)


def test_non_dataframe_is_rejected() -> None:
    with pytest.raises(SchemaError, match="expected a DataFrame"):
        TE_LOCUS_TABLE.validate({"te_id": ["a"]})  # type: ignore[arg-type]


def test_null_in_non_nullable_column() -> None:
    df = valid_loci()
    df.loc[0, "te_id"] = None
    with pytest.raises(SchemaError, match="non-nullable"):
        TE_LOCUS_TABLE.validate(df)


def test_nullable_column_accepts_nulls() -> None:
    pairs = pd.DataFrame(
        {
            "pair_id": ["p1"],
            "te_id_a": ["a"],
            "te_id_b": ["b"],
            "chrom": ["chr1"],
            "gap_bp": [100],
            "arm_len_min": [300],
            "same_family": [True],
            "family": ["Alu"],
            "transcript_context": ["intergenic"],
            "host_gene_id": [None],
            "duplex_score": [0.5],
        }
    )
    IR_PAIR_TABLE.validate(pairs)


def test_duplicate_values_in_unique_column() -> None:
    df = valid_loci()
    df.loc[1, "te_id"] = "a"
    with pytest.raises(SchemaError, match="must be unique"):
        TE_LOCUS_TABLE.validate(df)


def test_disallowed_categorical_value() -> None:
    df = valid_loci()
    df["strand"] = pd.Categorical(["+", "*"], categories=["+", "*"])
    with pytest.raises(SchemaError, match="disallowed value"):
        TE_LOCUS_TABLE.validate(df)


def test_value_below_minimum() -> None:
    df = valid_loci()
    df.loc[0, "divergence_pct"] = -1.0
    with pytest.raises(SchemaError, match="below permitted"):
        TE_LOCUS_TABLE.validate(df)


def test_value_above_maximum() -> None:
    df = valid_loci()
    df.loc[0, "divergence_pct"] = 101.0
    with pytest.raises(SchemaError, match="above permitted"):
        TE_LOCUS_TABLE.validate(df)


def test_wrong_dtype_is_named() -> None:
    df = valid_loci()
    df["start"] = df["start"].astype(float)
    with pytest.raises(SchemaError, match="expected int, got dtype"):
        TE_LOCUS_TABLE.validate(df)


def test_boolean_is_not_accepted_as_an_integer_count() -> None:
    """Booleans are an integer subtype in numpy but never a valid count."""
    counts = pd.DataFrame(
        {
            "feature_id": ["a"],
            "feature_type": pd.Categorical(
                ["gene"], categories=["te_locus", "te_subfamily", "gene"]
            ),
            "sample_id": ["S1"],
            "count": [True],
        }
    )
    with pytest.raises(SchemaError, match="expected int"):
        COUNT_TABLE.validate(counts)


def test_row_check_violation_is_counted() -> None:
    df = valid_loci()
    df.loc[0, "end"] = 50  # end <= start, and length no longer matches
    with pytest.raises(SchemaError, match=r"row\(s\) violate"):
        TE_LOCUS_TABLE.validate(df)


def test_length_consistency_is_enforced() -> None:
    """A length that disagrees with the coordinates is the classic parse bug."""
    df = valid_loci()
    df.loc[0, "length"] = 299
    with pytest.raises(SchemaError, match="length == end - start"):
        TE_LOCUS_TABLE.validate(df)


def test_pair_members_must_differ() -> None:
    pairs = pd.DataFrame(
        {
            "pair_id": ["p1"],
            "te_id_a": ["a"],
            "te_id_b": ["a"],
            "chrom": ["chr1"],
            "gap_bp": [100],
            "arm_len_min": [300],
            "same_family": [True],
            "family": ["Alu"],
            "transcript_context": ["intergenic"],
            "host_gene_id": [None],
            "duplex_score": [0.5],
        }
    )
    with pytest.raises(SchemaError, match="members differ"):
        IR_PAIR_TABLE.validate(pairs)


def test_all_problems_are_reported_together() -> None:
    """Fixing input one error per run wastes the user's day."""
    df = valid_loci().drop(columns=["chrom"])
    df.loc[0, "divergence_pct"] = -5.0
    df.loc[1, "te_id"] = df.loc[0, "te_id"]
    with pytest.raises(SchemaError) as exc:
        TE_LOCUS_TABLE.validate(df)
    message = str(exc.value)
    assert "missing required column" in message
    assert "below permitted" in message
    assert "must be unique" in message
    assert "problem(s)" in message


def test_duplex_score_bounds_are_enforced() -> None:
    pairs = pd.DataFrame(
        {
            "pair_id": ["p1"],
            "te_id_a": ["a"],
            "te_id_b": ["b"],
            "chrom": ["chr1"],
            "gap_bp": [100],
            "arm_len_min": [300],
            "same_family": [True],
            "family": ["Alu"],
            "transcript_context": ["intergenic"],
            "host_gene_id": [None],
            "duplex_score": [1.5],
        }
    )
    with pytest.raises(SchemaError, match="above permitted"):
        IR_PAIR_TABLE.validate(pairs)


def test_negative_counts_rejected() -> None:
    counts = pd.DataFrame(
        {
            "feature_id": ["a"],
            "feature_type": pd.Categorical(
                ["gene"], categories=["te_locus", "te_subfamily", "gene"]
            ),
            "sample_id": ["S1"],
            "count": [-1],
        }
    )
    with pytest.raises(SchemaError, match="below permitted"):
        COUNT_TABLE.validate(counts)


def test_score_table_accepts_negative_values() -> None:
    """A two-sided signature score is legitimately negative."""
    scores = pd.DataFrame(
        {
            "sample_id": ["S1"],
            "score_name": ["dormancy_score"],
            "value": [-0.42],
            "n_features_used": [20],
            "method": ["rank(arrest) - rank(proliferation)"],
        }
    )
    SCORE_TABLE.validate(scores)


# ------------------------------------------------------------- empty tables


@pytest.mark.parametrize("schema", [TE_LOCUS_TABLE, IR_PAIR_TABLE, COUNT_TABLE, SCORE_TABLE])
def test_empty_but_correctly_typed_tables_validate(schema: TableSchema) -> None:
    cols: dict[str, pd.Series] = {}
    for spec in schema.columns:
        dtype = {"int": "int64", "float": "float64", "bool": "bool"}.get(spec.kind, "object")
        cols[spec.name] = pd.Series(dtype=dtype)
    schema.validate(pd.DataFrame(cols))


# --------------------------------------------------------------- unit specs


def test_column_spec_reports_its_own_problems() -> None:
    spec = ColumnSpec("x", "int", min_value=0)
    problems = spec.check(pd.Series([-5, 1], dtype="int64"), "T")
    assert len(problems) == 1
    assert "T.x" in problems[0]


def test_column_spec_skips_range_checks_on_wrong_dtype() -> None:
    """A wrongly typed column must not emit confusing secondary errors."""
    spec = ColumnSpec("x", "int", min_value=0)
    problems = spec.check(pd.Series(["a", "b"]), "T")
    assert len(problems) == 1
    assert "expected int" in problems[0]


def test_unhandled_kind_raises_assertion() -> None:
    from dormite.schemas import _kind_matches

    with pytest.raises(AssertionError):
        _kind_matches(pd.Series([1]), "nonsense")  # type: ignore[arg-type]


def test_row_check_error_is_captured_not_raised() -> None:
    """A predicate that blows up must be reported, not crash validation."""
    schema = TableSchema(
        name="T",
        columns=(ColumnSpec("a", "int"),),
        row_checks=(("explodes", lambda d: d["missing_col"] > 0),),
    )
    with pytest.raises(SchemaError, match="errored"):
        schema.validate(pd.DataFrame({"a": np.array([1], dtype="int64")}))


def test_package_version_matches_pyproject() -> None:
    """The version is declared in two files; this is what stops them drifting.

    It drifted once already: pyproject.toml was bumped and __init__.py was not,
    so every provenance record written by the CLI claimed the old version.
    """
    import tomllib

    import dormite

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text())["project"]["version"]
    assert dormite.__version__ == declared, (
        f"dormite.__version__ is {dormite.__version__!r} but pyproject.toml "
        f"declares {declared!r}; update src/dormite/__init__.py"
    )
