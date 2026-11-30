
from fastapi import FastAPI

from app.core.config import get_settings
from app.core.logging import setup_logging, get_logger
from app.core.exception_handlers import register_exception_handlers

from app.api.routes.documents import router as documents_router


setup_logging()

settings = get_settings()

logger = get_logger(__name__)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Enterprise AI Research and Intelligence Platform",
    debug=settings.debug
)


register_exception_handlers(app)


# Register API routes
app.include_router(
    documents_router,
    prefix="/api/v1"
)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:

    logger.info("Health check endpoint called")

    return {
        "status": "healthy",
        "service": settings.app_name
    }
