
from pydantic import BaseModel, ConfigDict, Field


class GeneratedAnswer(BaseModel):
    """Structured answer generated from retrieved financial evidence."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        description="Answer based strictly on the supplied evidence."
    )

    citations: list[str] = Field(
        default_factory=list,
        description="Evidence IDs supporting the answer, such as E1 or E2."
    )

    insufficient_evidence: bool = Field(
        description="True if the evidence cannot adequately answer the question."
    )
