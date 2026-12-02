
from __future__ import annotations

from dataclasses import dataclass

from app.schemas.answer import GeneratedAnswer
from app.services.context_builder import EvidenceContext


@dataclass(frozen=True)
class CitationValidationResult:
    """Result of validating generated answer citations."""

    is_valid: bool
    errors: list[str]
    valid_citations: list[str]
    unknown_citations: list[str]
    duplicate_citations: list[str]


class CitationValidator:
    """Validates LLM citations against retrieved evidence."""

    def validate(
        self,
        answer: GeneratedAnswer,
        context: EvidenceContext,
    ) -> CitationValidationResult:

        available_ids = {
            item.evidence_id
            for item in context.evidence
        }

        citations = answer.citations

        unknown = [
            citation
            for citation in citations
            if citation not in available_ids
        ]

        seen: set[str] = set()
        duplicates: list[str] = []

        for citation in citations:
            if citation in seen and citation not in duplicates:
                duplicates.append(citation)

            seen.add(citation)

        errors: list[str] = []

        if unknown:
            errors.append(
                f"Unknown evidence IDs: {unknown}"
            )

        if duplicates:
            errors.append(
                f"Duplicate citations: {duplicates}"
            )

        if answer.insufficient_evidence and citations:
            errors.append(
                "An insufficient-evidence answer must not contain citations."
            )

        if not answer.insufficient_evidence and not citations:
            errors.append(
                "A sufficient-evidence answer must contain citations."
            )

        valid_citations = [
            citation
            for citation in citations
            if citation in available_ids
        ]

        return CitationValidationResult(
            is_valid=not errors,
            errors=errors,
            valid_citations=valid_citations,
            unknown_citations=unknown,
            duplicate_citations=duplicates,
        )
