
import json
from functools import lru_cache
from threading import Lock
from uuid import UUID

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.exceptions import FinSightError


logger = get_logger(__name__)

# Protect the shared converter from concurrent access.
_conversion_lock = Lock()


@lru_cache(maxsize=1)
def get_document_converter() -> DocumentConverter:

    settings = get_settings()

    pipeline_options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        document_timeout=settings.document_timeout_seconds,
    )

    # Match the accurate TableFormer configuration
    # used in our earlier successful experiment.
    pipeline_options.table_structure_options.mode = (
        TableFormerMode.ACCURATE
    )

    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        },
    )


def save_document_artifacts(
    document_id: UUID,
    markdown: str,
    structured_data: dict,
) -> None:

    settings = get_settings()

    output_dir = settings.processed_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    markdown_path = output_dir / f"{document_id}.md"
    json_path = output_dir / f"{document_id}.json"

    markdown_temp = output_dir / f"{document_id}.md.tmp"
    json_temp = output_dir / f"{document_id}.json.tmp"

    try:

        markdown_temp.write_text(
            markdown,
            encoding="utf-8",
        )

        json_temp.write_text(
            json.dumps(
                structured_data,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        markdown_temp.replace(markdown_path)
        json_temp.replace(json_path)

    except Exception:

        markdown_temp.unlink(missing_ok=True)
        json_temp.unlink(missing_ok=True)

        raise


def parse_pdf(document_id: UUID) -> dict:

    settings = get_settings()

    pdf_path = settings.upload_dir / f"{document_id}.pdf"

    # 1. Verify document exists.
    if not pdf_path.is_file():

        raise FinSightError(
            message="Document not found.",
            status_code=404,
            error_code="DOCUMENT_NOT_FOUND",
        )

    logger.info(
        "Starting document parsing | document_id=%s",
        document_id,
    )

    try:

        # 2. Convert PDF using Docling.
        with _conversion_lock:

            converter = get_document_converter()

            result = converter.convert(
                pdf_path,
                raises_on_error=False,
                max_num_pages=settings.max_pdf_pages,
                max_file_size=settings.max_upload_size_bytes,
            )

        # 3. Check conversion status.
        conversion_status = result.status.value

        if conversion_status not in {
            "success",
            "partial_success",
        }:

            logger.error(
                "Document conversion failed | id=%s | "
                "status=%s | errors=%s",
                document_id,
                conversion_status,
                result.errors,
            )

            raise FinSightError(
                message="Unable to process this PDF.",
                status_code=422,
                error_code="DOCUMENT_PARSING_FAILED",
            )

        # 4. Get structured document.
        document = result.document

        # 5. Log individual Docling conversion issues.
        for index, error in enumerate(
            result.errors,
            start=1,
        ):
            logger.warning(
                "Docling conversion issue %s | "
                "document_id=%s | error=%s",
                index,
                document_id,
                error,
            )

        # 6. Export document into two formats.
        markdown = document.export_to_markdown()

        structured_data = document.export_to_dict()

        # 7. Log extraction statistics.
        table_count = len(document.tables)

        logger.info(
            "Docling extraction summary | id=%s | "
            "pages=%s | texts=%s | tables=%s | pictures=%s",
            document_id,
            len(document.pages),
            len(document.texts),
            table_count,
            len(document.pictures),
        )

        if table_count == 0:
            logger.warning(
                "No tables detected | document_id=%s",
                document_id,
            )

        # 8. Save extracted content.
        save_document_artifacts(
            document_id=document_id,
            markdown=markdown,
            structured_data=structured_data,
        )

        # 9. Calculate document statistics.
        response = {
            "document_id": document_id,
            "status": conversion_status,
            "page_count": len(document.pages),
            "table_count": table_count,
            "markdown_characters": len(markdown),
            "conversion_issue_count": len(result.errors),
        }

        logger.info(
            "Document parsing completed | id=%s | "
            "pages=%s | tables=%s | status=%s",
            document_id,
            response["page_count"],
            response["table_count"],
            conversion_status,
        )

        return response

    except FinSightError:
        raise

    except Exception as exc:

        logger.exception(
            "Unexpected document parsing error | id=%s",
            document_id,
        )

        raise FinSightError(
            message=(
                "An internal error occurred while "
                "processing the document."
            ),
            status_code=500,
            error_code="DOCUMENT_PROCESSING_ERROR",
        ) from exc
