
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class DocumentUploadResponse(BaseModel):

    document_id: UUID
    filename: str
    media_type: str
    size_bytes: int

    status: Literal["uploaded"] = "uploaded"
