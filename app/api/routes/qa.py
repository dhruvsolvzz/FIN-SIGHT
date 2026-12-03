
from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_rag_service
from app.schemas.qa import QARequest
from app.schemas.rag import RAGResponse
from app.services.rag_service import RAGService


router = APIRouter(
    prefix="/qa",
    tags=["Question Answering"]
)


@router.post(
    "/ask",
    response_model=RAGResponse,
    status_code=200
)
def ask_question(
    request: QARequest,
    rag_service: Annotated[RAGService, Depends(get_rag_service)]
) -> RAGResponse:

    return rag_service.ask(
        question=request.question,
        top_k=request.top_k,
        document_id=(
            str(request.document_id)
            if request.document_id
            else None
        ),
        table_index=request.table_index,
        section=request.section,
        page_number=request.page_number,
        chunk_type=request.chunk_type,
        include_review=request.include_review,
    )
