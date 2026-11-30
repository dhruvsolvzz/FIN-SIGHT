
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile

from app.core.config import get_settings
from app.core.exceptions import FinSightError


CHUNK_SIZE = 1024 * 1024  # 1 MB


def save_pdf_upload(
    upload: UploadFile,
    document_id: UUID
) -> int:

    settings = get_settings()

    original_filename = upload.filename or ""

    # Validate file extension
    if Path(original_filename).suffix.lower() != ".pdf":
        raise FinSightError(
            message="Only PDF files are supported.",
            status_code=415,
            error_code="UNSUPPORTED_FILE_TYPE"
        )

    # Create upload directory if it doesn't exist
    upload_dir = settings.upload_dir

    upload_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Never use the user's filename for disk storage
    temp_path = upload_dir / f"{document_id}.part"
    final_path = upload_dir / f"{document_id}.pdf"

    upload.file.seek(0)

    total_size = 0

    try:

        with temp_path.open("xb") as destination:

            # Inspect the beginning of the file
            header = upload.file.read(1024)

            if b"%PDF-" not in header:
                raise FinSightError(
                    message="Invalid PDF file.",
                    status_code=415,
                    error_code="INVALID_PDF_SIGNATURE"
                )

            total_size += len(header)

            if total_size > settings.max_upload_size_bytes:
                raise FinSightError(
                    message="File exceeds the maximum allowed size.",
                    status_code=413,
                    error_code="FILE_TOO_LARGE"
                )

            destination.write(header)

            # Read and write the remaining file in chunks
            while chunk := upload.file.read(CHUNK_SIZE):

                total_size += len(chunk)

                if total_size > settings.max_upload_size_bytes:
                    raise FinSightError(
                        message="File exceeds the maximum allowed size.",
                        status_code=413,
                        error_code="FILE_TOO_LARGE"
                    )

                destination.write(chunk)

        # Move completed upload to its final location
        temp_path.replace(final_path)

        return total_size

    except Exception:
        # Remove incomplete uploads
        temp_path.unlink(missing_ok=True)
        raise
