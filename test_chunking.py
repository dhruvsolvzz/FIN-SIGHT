
import json
from pathlib import Path
from uuid import uuid4

from docling.document_converter import DocumentConverter

from app.ingestion.chunker import (
    build_chunks,
    save_chunks,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "uploads"
    / "sample_report.pdf"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    if not PDF_PATH.is_file():
        raise FileNotFoundError(PDF_PATH)

    # Generate a unique ID for this processing run
    document_id = uuid4()

    print(f"Document ID: {document_id}")
    print("Converting PDF...")

    converter = DocumentConverter()

    result = converter.convert(
        PDF_PATH,
        raises_on_error=False,
        max_num_pages=300,
        max_file_size=20 * 1024 * 1024,
    )

    if result.status.value not in {
        "success",
        "partial_success"
    }:

        for error in result.errors:
            print(error)

        raise RuntimeError("PDF conversion failed")

    document = result.document

    # --------------------------------------------------
    # Save original structured Docling document
    # --------------------------------------------------

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    docling_json_path = (
        PROCESSED_DIR / f"{document_id}.json"
    )

    docling_json_path.write_text(
        json.dumps(
            document.export_to_dict(),
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(f"Docling JSON saved: {docling_json_path}")

    # --------------------------------------------------
    # Build chunks
    # --------------------------------------------------

    print("\nBuilding chunks...")

    chunks = build_chunks(
        document=document,
        document_id=document_id,
    )

    # --------------------------------------------------
    # Save generated chunks
    # --------------------------------------------------

    output_path = save_chunks(
        document_id=document_id,
        chunks=chunks,
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("CHUNKING COMPLETED")
    print("=" * 60)

    print(f"Document ID: {document_id}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Saved at: {output_path}")

    for chunk in chunks:

        print("\n" + "=" * 80)

        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Tokens: {chunk['token_count']}")
        print(f"Pages: {chunk['page_numbers']}")
        print(f"Headings: {chunk['headings']}")

        print("\nCONTENT:")
        print(chunk["content"])

    print("\nOriginal Docling JSON:")
    print(docling_json_path)


if __name__ == "__main__":
    main()
