"""Data contracts for dormiTE.

Every table that crosses a module boundary is declared here and validated on the
way in. The rationale is blunt: silent coercion of a count matrix is how wrong
biology gets published. A malformed input must raise, not be quietly fixed.

Schemas are declarative so that the same declaration drives validation, the
documentation table, and the test fixtures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

__all__ = [
    "COUNT_TABLE",
    "IR_PAIR_TABLE",
    "SAMPLE_TABLE",
    "SCORE_TABLE",
    "TE_LOCUS_TABLE",
    "ColumnSpec",
    "SchemaError",
    "TableSchema",
    "validate",
]


class SchemaError(ValueError):
    """Raised when a table violates its declared contract.

    Subclasses ``ValueError`` so that callers who only care that the input was
    bad need not import this module.
    """


Kind = Literal["int", "float", "str", "bool", "category"]


@dataclass(frozen=True)
class ColumnSpec:
    """Declared constraints for a single column."""

    name: str
    kind: Kind
    nullable: bool = False
    unique: bool = False
    allowed: tuple[Any, ...] | None = None
    min_value: float | None = None
    max_value: float | None = None
    description: str = ""

    def check(self, series: pd.Series, table_name: str) -> list[str]:
        """Return a list of human-readable problems; empty means valid."""
        problems: list[str] = []
        where = f"{table_name}.{self.name}"

        if not self.nullable and series.isna().any():
            n = int(series.isna().sum())
            problems.append(f"{where}: {n} null value(s) in a non-nullable column")

        non_null = series.dropna()

        if not _kind_matches(non_null, self.kind):
            problems.append(f"{where}: expected {self.kind}, got dtype {series.dtype!s}")
            # Range and membership checks on a wrongly typed column would only
            # produce confusing secondary errors.
            return problems

        if self.unique and non_null.duplicated().any():
            dupes = non_null[non_null.duplicated()].unique()[:5].tolist()
            problems.append(f"{where}: values must be unique; repeated e.g. {dupes}")

        if self.allowed is not None:
            bad = set(non_null.unique()) - set(self.allowed)
            if bad:
                problems.append(
                    f"{where}: disallowed value(s) {sorted(map(str, bad))[:5]}; "
                    f"allowed {list(self.allowed)}"
                )

        if self.kind in ("int", "float") and len(non_null):
            if self.min_value is not None and float(non_null.min()) < self.min_value:
                problems.append(
                    f"{where}: minimum {non_null.min()} below permitted {self.min_value}"
                )
            if self.max_value is not None and float(non_null.max()) > self.max_value:
                problems.append(
                    f"{where}: maximum {non_null.max()} above permitted {self.max_value}"
                )

        return problems


def _kind_matches(series: pd.Series, kind: Kind) -> bool:
    dt = series.dtype
    if kind == "int":
        # Boolean is an integer subtype in numpy but never an acceptable count.
        return bool(pd.api.types.is_integer_dtype(dt) and not pd.api.types.is_bool_dtype(dt))
    if kind == "float":
        return bool(pd.api.types.is_float_dtype(dt) or pd.api.types.is_integer_dtype(dt))
    if kind == "bool":
        return bool(pd.api.types.is_bool_dtype(dt))
    if kind == "category":
        return bool(
            isinstance(dt, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(dt)
            or pd.api.types.is_string_dtype(dt)
        )
    if kind == "str":
        return bool(pd.api.types.is_object_dtype(dt) or pd.api.types.is_string_dtype(dt))
    raise AssertionError(f"unhandled kind {kind!r}")  # pragma: no cover


@dataclass(frozen=True)
class TableSchema:
    """A named set of required columns plus cross-column invariants."""

    name: str
    columns: tuple[ColumnSpec, ...]
    row_checks: tuple[tuple[str, Any], ...] = field(default=())

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def validate(self, df: pd.DataFrame, *, allow_extra: bool = True) -> pd.DataFrame:
        """Validate ``df`` against this schema, returning it unchanged.

        Raises :class:`SchemaError` listing *every* problem found, not just the
        first: fixing input one error per run is a waste of the user's day.
        """
        if not isinstance(df, pd.DataFrame):
            raise SchemaError(f"{self.name}: expected a DataFrame, got {type(df).__name__}")

        problems: list[str] = []

        missing = [c for c in self.column_names if c not in df.columns]
        if missing:
            problems.append(f"{self.name}: missing required column(s) {missing}")

        if not allow_extra:
            extra = [c for c in df.columns if c not in self.column_names]
            if extra:
                problems.append(f"{self.name}: unexpected column(s) {extra}")

        for spec in self.columns:
            if spec.name in df.columns:
                problems.extend(spec.check(df[spec.name], self.name))

        if not missing:
            for label, predicate in self.row_checks:
                try:
                    ok = predicate(df)
                except Exception as exc:  # pragma: no cover - defensive
                    problems.append(f"{self.name}: row check {label!r} errored: {exc}")
                    continue
                bad = int((~np.asarray(ok)).sum())
                if bad:
                    problems.append(f"{self.name}: {bad} row(s) violate {label!r}")

        if problems:
            raise SchemaError(
                f"{self.name} failed validation with {len(problems)} problem(s):\n  - "
                + "\n  - ".join(problems)
            )
        return df


def validate(df: pd.DataFrame, schema: TableSchema, *, allow_extra: bool = True) -> pd.DataFrame:
    """Functional alias for :meth:`TableSchema.validate`."""
    return schema.validate(df, allow_extra=allow_extra)


# --------------------------------------------------------------------------
# The five contracts. Coordinates are 0-based half-open throughout, matching
# BED. RepeatMasker's 1-based inclusive coordinates are converted on parse, in
# exactly one place (annotation.py), so that nothing downstream has to remember
# which convention it is holding.
# --------------------------------------------------------------------------

STRANDS = ("+", "-")

TE_LOCUS_TABLE = TableSchema(
    name="TeLocusTable",
    columns=(
        ColumnSpec("te_id", "str", unique=True, description="stable locus identifier"),
        ColumnSpec("chrom", "str", description="contig name as given by the annotation"),
        ColumnSpec("start", "int", min_value=0, description="0-based inclusive start"),
        ColumnSpec("end", "int", min_value=1, description="0-based exclusive end"),
        ColumnSpec("strand", "category", allowed=STRANDS),
        ColumnSpec("repeat_name", "str", description="element name, e.g. AluSx1"),
        ColumnSpec("repeat_class", "str", description="e.g. SINE, LINE, LTR"),
        ColumnSpec("repeat_family", "str", description="e.g. Alu, L1, ERV1"),
        ColumnSpec("divergence_pct", "float", min_value=0.0, max_value=100.0),
        ColumnSpec("length", "int", min_value=1),
    ),
    row_checks=(
        ("end > start", lambda d: d["end"] > d["start"]),
        ("length == end - start", lambda d: d["length"] == d["end"] - d["start"]),
    ),
)

IR_PAIR_TABLE = TableSchema(
    name="IrPairTable",
    columns=(
        ColumnSpec("pair_id", "str", unique=True),
        ColumnSpec("te_id_a", "str", description="upstream member"),
        ColumnSpec("te_id_b", "str", description="downstream member"),
        ColumnSpec("chrom", "str"),
        ColumnSpec("gap_bp", "int", min_value=0, description="inner-edge separation"),
        ColumnSpec("arm_len_min", "int", min_value=1),
        ColumnSpec("same_family", "bool"),
        ColumnSpec("family", "str"),
        ColumnSpec("transcript_context", "category"),
        ColumnSpec("host_gene_id", "str", nullable=True),
        ColumnSpec("duplex_score", "float", min_value=0.0, max_value=1.0),
    ),
    row_checks=(("members differ", lambda d: d["te_id_a"] != d["te_id_b"]),),
)

FEATURE_TYPES = ("te_locus", "te_subfamily", "gene")

COUNT_TABLE = TableSchema(
    name="CountTable",
    columns=(
        ColumnSpec("feature_id", "str"),
        ColumnSpec("feature_type", "category", allowed=FEATURE_TYPES),
        ColumnSpec("sample_id", "str"),
        ColumnSpec("count", "int", min_value=0, description="raw counts, never normalised"),
    ),
)

SAMPLE_TABLE = TableSchema(
    name="SampleTable",
    columns=(ColumnSpec("sample_id", "str", unique=True),),
)

SURVIVAL_COLUMNS = (
    ColumnSpec("time", "float", min_value=0.0, description="follow-up time"),
    ColumnSpec("event", "int", allowed=(0, 1), description="1 = event observed"),
)

SCORE_TABLE = TableSchema(
    name="ScoreTable",
    columns=(
        ColumnSpec("sample_id", "str"),
        ColumnSpec("score_name", "str"),
        ColumnSpec("value", "float"),
        ColumnSpec("n_features_used", "int", min_value=0),
        ColumnSpec("method", "str"),
    ),
)
