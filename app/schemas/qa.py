
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class QARequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=4000,
        description="Question about the uploaded financial report."
    )

    document_id: UUID | None = None

    top_k: int = Field(default=5, ge=1, le=20)

    table_index: int | None = Field(default=None, ge=0)

    section: str | None = Field(default=None, max_length=200)

    page_number: int | None = Field(default=None, ge=1)

    chunk_type: str | None = Field(default=None, max_length=100)

    include_review: bool = False
