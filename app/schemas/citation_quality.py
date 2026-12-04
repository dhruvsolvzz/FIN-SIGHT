
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CitationAssessment(BaseModel):
    """Relevance assessment for one citation attached to one claim."""

    model_config = ConfigDict(extra="forbid")

    claim_index: int = Field(
        ge=0,
        description="Zero-based index of the claim.",
    )

    citation_id: str = Field(
        min_length=1,
        description="Evidence ID being evaluated.",
    )

    verdict: Literal[
        "relevant",
        "irrelevant",
        "contradictory",
        "uncertain",
    ] = Field(
        description=(
            "Whether this citation contributes meaningful "
            "support, is irrelevant, contradicts the claim, "
            "or has an uncertain contribution."
        )
    )

    explanation: str = Field(
        min_length=1,
        description="Brief explanation grounded in the evidence.",
    )


class CitationQualityReport(BaseModel):
    """Structured citation-level evaluation report."""

    model_config = ConfigDict(extra="forbid")

    assessments: list[CitationAssessment] = Field(
        description=(
            "One assessment for every citation attached to "
            "every claim. Preserve claim indices and citation IDs."
        )
    )
