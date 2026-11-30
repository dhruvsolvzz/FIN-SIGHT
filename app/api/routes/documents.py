
from typing import Annotated
from uuid import uuid4
from uuid import UUID

from app.services.document_parser import parse_pdf
from app.schemas.document import DocumentParseResponse
from fastapi import APIRouter, File, UploadFile, status

from app.schemas.document import DocumentUploadResponse
from app.services.document_storage import save_pdf_upload
from app.core.logging import get_logger


logger = get_logger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED
)
def upload_document(
    file: Annotated[
        UploadFile,
        File(description="Upload a PDF financial report")
    ]
) -> DocumentUploadResponse:

    document_id = uuid4()

    size_bytes = save_pdf_upload(
        upload=file,
        document_id=document_id
    )

    # Keep the original filename as metadata only
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]

    logger.info(
        "Document uploaded successfully | ID: %s | Size: %s bytes",
        document_id,
        size_bytes
    )

    return DocumentUploadResponse(
        document_id=document_id,
        filename=filename,
        media_type="application/pdf",
        size_bytes=size_bytes,
        status="uploaded"
    )
    # TODO: Add error handling


@router.post(
    "/{document_id}/parse",
    response_model=DocumentParseResponse,
    status_code=200
)
def parse_document(
    document_id: UUID
) -> DocumentParseResponse:

    return DocumentParseResponse(**parse_pdf(document_id))
