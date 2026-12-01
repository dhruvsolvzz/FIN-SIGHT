
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class FinSightBaseSchema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


class FinancialColumnValue(FinSightBaseSchema):
    """
    One value from a financial table row.

    Original text is preserved exactly.
    No numeric conversion or financial interpretation happens here.
    """

    column_index: int = Field(ge=0)
    column_header: str | None = None
    raw_value: str = ""


class ChunkSource(FinSightBaseSchema):
    """Where this chunk originated in the source document."""

    document_id: str

    source_type: Literal[
        "financial_table_row",
        "standalone_financial_text",
    ]

    page_numbers: list[int] = Field(default_factory=list)

    table_index: int | None = None
    row_index: int | None = None

    source_text_index: int | None = None
    source_ref: str | None = None

    provenance: dict[str, Any] = Field(default_factory=dict)


class FinancialTableContext(FinSightBaseSchema):
    """Context inherited from the table containing the row."""

    table_index: int
    table_label: str | None = None

    section: str | None = None
    parent_label: str | None = None

    column_headers: list[str] = Field(default_factory=list)


class ChunkNormalization(FinSightBaseSchema):
    """Records a verified reconstruction applied during chunking."""

    applied: bool = False
    reason: str | None = None

    source_rows: list[int] = Field(default_factory=list)
    original_fragments: list[str] = Field(default_factory=list)


class FinancialChunk(FinSightBaseSchema):
    """
    A retrieval-ready financial chunk.

    `content` is intended for embedding and retrieval.
    Other fields preserve structured information, normalization
    history, and source provenance.
    """

    chunk_id: str
    document_id: str

    chunk_type: Literal[
        "financial_table_row",
        "standalone_financial_text",
    ]

    content: str

    source: ChunkSource
    table_context: FinancialTableContext | None = None

    # Exact label extracted from the source.
    raw_label: str | None = None

    # Label reconstructed through a verified normalization.
    normalized_label: str | None = None

    # Possible adjacent label fragments that have not been merged.
    label_continuation_candidates: list[str] = Field(
        default_factory=list
    )

    column_values: list[FinancialColumnValue] = Field(
        default_factory=list
    )

    # Values reconstructed through verified normalization.
    normalized_values: dict[str, str] = Field(
        default_factory=dict
    )

    # Audit trail for any reconstruction.
    normalization: ChunkNormalization = Field(
        default_factory=ChunkNormalization
    )

    # Original cells, including empty and merged-cell positions.
    raw_cells: list[dict[str, Any]] = Field(
        default_factory=list
    )

    needs_review: bool = False
    review_reasons: list[str] = Field(
        default_factory=list
    )


class ChunkedDocument(FinSightBaseSchema):
    """Complete output of the financial chunking pipeline."""

    schema_name: Literal["FinSightChunkedDocument"] = (
        "FinSightChunkedDocument"
    )

    document_id: str

    source_schema_name: str
    source_version: str | None = None

    chunk_count: int = Field(ge=0)

    chunks: list[FinancialChunk] = Field(
        default_factory=list
    )
