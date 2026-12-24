"""dormiTE — transposable element programmes and inverted-repeat dsRNA potential.

An integration layer for asking whether dormant (G0-arrested) cancer cells carry
a distinct locus-resolved transposable element programme, and whether the
immunogenic — inverted-repeat, duplex-forming — fraction of that programme
relates to patient outcome.

The package consumes locus-level TE counts produced by established quantifiers
(Telescope, TEtranscripts, TElocal, MAJEC, SQuIRE) rather than producing them,
and ranks candidate RNA duplexes with a documented heuristic rather than
reimplementing thermodynamic folding. See ``docs/ARCHITECTURE.md`` §0 for the
scope boundary.
"""

from __future__ import annotations

__version__ = "0.2.0"

from .annotation import (
    GeneModels,
    IntervalIndex,
    annotate_exon_overlap,
    build_gene_models,
    parse_repeatmasker_out,
    read_gtf,
)
from .irpairs import IrPairParams, duplex_score, find_ir_pairs
from .schemas import (
    COUNT_TABLE,
    IR_PAIR_TABLE,
    SAMPLE_TABLE,
    SCORE_TABLE,
    TE_LOCUS_TABLE,
    SchemaError,
    validate,
)

__all__ = [
    "COUNT_TABLE",
    "IR_PAIR_TABLE",
    "SAMPLE_TABLE",
    "SCORE_TABLE",
    "TE_LOCUS_TABLE",
    "GeneModels",
    "IntervalIndex",
    "IrPairParams",
    "SchemaError",
    "__version__",
    "annotate_exon_overlap",
    "build_gene_models",
    "duplex_score",
    "find_ir_pairs",
    "parse_repeatmasker_out",
    "read_gtf",
    "validate",
]
