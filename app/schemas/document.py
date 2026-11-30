
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class DocumentUploadResponse(BaseModel):

    document_id: UUID
    filename: str
    media_type: str
    size_bytes: int

    status: Literal["uploaded"] = "uploaded"


class DocumentParseResponse(BaseModel):

    document_id: UUID

    status: Literal[
        "success",
        "partial_success"
    ]

    page_count: int
    table_count: int
    markdown_characters: int
    conversion_issue_count: int