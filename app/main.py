
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.core.logging import setup_logging, get_logger
from app.core.exception_handlers import register_exception_handlers

from app.api.routes.documents import router as documents_router
from app.api.routes.qa import router as qa_router

from app.services.qdrant_store import QdrantStore
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService
from app.services.context_builder import ContextBuilder
from app.services.answer_generator import AnswerGenerator
from app.services.citation_validator import CitationValidator
from app.services.faithfulness_verifier import FaithfulnessVerifier
from app.services.rag_service import RAGService


setup_logging()

settings = get_settings()

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Initializing FinSight RAG services")

    store = QdrantStore()

    try:
        embedding_service = EmbeddingService()

        retrieval_service = RetrievalService(
            store=store,
            embedding_service=embedding_service,
        )

        context_builder = ContextBuilder()

        answer_generator = AnswerGenerator(
            model_name=settings.groq_model,
        )

        citation_validator = CitationValidator()

        faithfulness_verifier = FaithfulnessVerifier()

        rag_service = RAGService(
            retrieval_service=retrieval_service,
            context_builder=context_builder,
            answer_generator=answer_generator,
            citation_validator=citation_validator,
            faithfulness_verifier=faithfulness_verifier,
        )

        app.state.rag_service = rag_service

        logger.info("FinSight RAG services initialized")

        yield

    finally:
        store.close()
        logger.info("FinSight services shut down")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Financial Document Intelligence and RAG Platform",
    debug=settings.debug,
    lifespan=lifespan,
)


register_exception_handlers(app)


app.include_router(
    documents_router,
    prefix="/api/v1",
)

app.include_router(
    qa_router,
    prefix="/api/v1",
)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:

    logger.info("Health check endpoint called")

    return {
        "status": "healthy",
        "service": settings.app_name,
    }
