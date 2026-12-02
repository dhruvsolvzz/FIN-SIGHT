
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class EvidenceSource(BaseModel):
    """Original location and provenance of retrieved evidence."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str

    page_numbers: list[int] = Field(default_factory=list)

    table_index: int | None = None
    table_label: str | None = None
    row_index: int | None = None

    chunk_type: str
    section: str | None = None
    parent_label: str | None = None

    retrieval_score: float
    needs_review: bool = False


class EvidenceItem(BaseModel):
    """A single retrieved financial evidence item."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    content: str = Field(min_length=1)
    source: EvidenceSource


class EvidenceContext(BaseModel):
    """Validated evidence context for answer generation."""

    model_config = ConfigDict(extra="forbid")

    question: str
    evidence: list[EvidenceItem]

    @property
    def evidence_count(self) -> int:
        return len(self.evidence)


class ContextBuilder:
    """Builds traceable evidence from retrieval results."""

    def build(
        self,
        question: str,
        retrieval_results: list,
    ) -> EvidenceContext:

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        evidence_items: list[EvidenceItem] = []

        for rank, result in enumerate(retrieval_results, start=1):

            if not result.content or not result.content.strip():
                continue

            source = EvidenceSource(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                page_numbers=result.page_numbers,
                table_index=result.table_index,
                table_label=result.table_label,
                row_index=result.row_index,
                chunk_type=result.chunk_type,
                section=result.section,
                parent_label=result.parent_label,
                retrieval_score=result.score,
                needs_review=result.needs_review,
            )

            evidence_items.append(
                EvidenceItem(
                    evidence_id=f"E{rank}",
                    content=result.content.strip(),
                    source=source,
                )
            )

        return EvidenceContext(
            question=question,
            evidence=evidence_items,
        )
