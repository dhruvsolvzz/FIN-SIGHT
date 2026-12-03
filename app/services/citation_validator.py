
from dataclasses import dataclass, field

from app.schemas.answer import GeneratedAnswer
from app.services.context_builder import EvidenceContext


@dataclass
class CitationValidationResult:
    """Result of structural citation validation."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    valid_citations: list[str] = field(default_factory=list)
    unknown_citations: list[str] = field(default_factory=list)
    duplicate_citations: list[str] = field(default_factory=list)


class CitationValidator:
    """Validates citation references and claim-level citation structure."""

    def validate(
        self,
        answer: GeneratedAnswer,
        context: EvidenceContext,
    ) -> CitationValidationResult:

        available_ids = {
            item.evidence_id
            for item in context.evidence
        }

        errors: list[str] = []
        valid_citations: list[str] = []
        unknown_citations: list[str] = []
        duplicate_citations: list[str] = []

        seen_valid: set[str] = set()
        seen_unknown: set[str] = set()

        if answer.insufficient_evidence and answer.claims:
            errors.append(
                "Answer is marked insufficient but contains claims."
            )

        if not answer.insufficient_evidence and not answer.claims:
            errors.append(
                "Answer is marked sufficient but contains no claims."
            )

        for index, claim in enumerate(answer.claims, start=1):
            claim_label = f"Claim {index}"

            if not claim.text.strip():
                errors.append(f"{claim_label} has empty text.")

            if not claim.citations:
                errors.append(
                    f"{claim_label} has no supporting citations."
                )
                continue

            claim_seen: set[str] = set()

            for citation_id in claim.citations:

                if citation_id in claim_seen:
                    if citation_id not in duplicate_citations:
                        duplicate_citations.append(citation_id)

                    errors.append(
                        f"{claim_label} contains duplicate citation "
                        f"'{citation_id}'."
                    )
                    continue

                claim_seen.add(citation_id)

                if citation_id not in available_ids:
                    if citation_id not in seen_unknown:
                        unknown_citations.append(citation_id)
                        seen_unknown.add(citation_id)

                    errors.append(
                        f"{claim_label} references unknown evidence "
                        f"ID '{citation_id}'."
                    )
                    continue

                if citation_id not in seen_valid:
                    valid_citations.append(citation_id)
                    seen_valid.add(citation_id)

        return CitationValidationResult(
            is_valid=not errors,
            errors=errors,
            valid_citations=valid_citations,
            unknown_citations=unknown_citations,
            duplicate_citations=duplicate_citations,
        )
