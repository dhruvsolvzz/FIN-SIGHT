
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ClaimVerification(BaseModel):
    """Verification result for one generated factual claim."""

    model_config = ConfigDict(extra="forbid")

    claim_index: int = Field(
        ge=0,
        description="Zero-based index of the claim being verified.",
    )

    verdict: Literal[
        "supported",
        "unsupported",
        "uncertain",
    ] = Field(
        description=(
            "Whether the cited evidence directly supports "
            "the factual claim."
        )
    )

    explanation: str = Field(
        min_length=1,
        description=(
            "Brief explanation based only on the supplied evidence."
        ),
    )


class FaithfulnessReport(BaseModel):
    """Structured output from the faithfulness verifier."""

    model_config = ConfigDict(extra="forbid")

    verifications: list[ClaimVerification] = Field(
        description=(
            "One verification result for every claim, "
            "in the same order as the input claims."
        )
    )
