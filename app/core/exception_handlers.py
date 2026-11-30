
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse
from fastapi import FastAPI
from app.core.exceptions import FinSightError
from app.core.logging import get_logger


logger = get_logger(__name__)


async def handle_finsight_error(
    request: Request,
    exc: FinSightError
) -> JSONResponse:

    logger.warning(
        "Application error %s on %s %s",
        exc.error_code,
        request.method,
        request.url.path
    )

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.error_code,
                "message": exc.message
            }
        }
    )


async def handle_http_error(
    request: Request,
    exc: StarletteHTTPException
) -> JSONResponse:

    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content={
            "error": {
                "code": "HTTP_ERROR",
                "message": str(exc.detail)
            }
        }
    )


async def handle_validation_error(
    request: Request,
    exc: RequestValidationError
) -> JSONResponse:

    details = [
        {
            "field": ".".join(str(part) for part in error["loc"]),
            "message": error["msg"],
            "type": error["type"]
        }
        for error in exc.errors()
    ]

    logger.warning(
        "Request validation failed on %s %s",
        request.method,
        request.url.path
    )

    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Request validation failed",
                "details": details
            }
        }
    )


async def handle_unexpected_error(
    request: Request,
    exc: Exception
) -> JSONResponse:

    logger.exception(
        "Unexpected error during %s %s",
        request.method,
        request.url.path
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred."
            }
        }
    )

def register_exception_handlers(app: FastAPI) -> None:

    app.add_exception_handler(
        FinSightError,
        handle_finsight_error
    )

    app.add_exception_handler(
        StarletteHTTPException,
        handle_http_error
    )

    app.add_exception_handler(
        RequestValidationError,
        handle_validation_error
    )

    app.add_exception_handler(
        Exception,
        handle_unexpected_error
    )
