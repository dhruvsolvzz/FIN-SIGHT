
from pydantic import BaseModel, ConfigDict, Field


class AnswerClaim(BaseModel):
    """One factual claim supported by retrieved evidence."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        description="One self-contained factual statement."
    )

    citations: list[str] = Field(
        description="Evidence IDs directly supporting this claim."
    )


class GeneratedAnswer(BaseModel):
    """Structured claims generated from financial evidence."""

    model_config = ConfigDict(extra="forbid")

    claims: list[AnswerClaim] = Field(
        default_factory=list,
        description=(
            "Individual factual claims. Every claim must have "
            "its own supporting evidence IDs."
        ),
    )

    insufficient_evidence: bool = Field(
        description=(
            "True when the supplied evidence cannot adequately "
            "answer the question."
        )
    )
