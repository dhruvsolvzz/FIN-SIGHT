
from pathlib import Path

from docling.document_converter import DocumentConverter


# Replace this with your actual uploaded PDF filename
PDF_PATH = Path(
    "data/uploads/Deficiency_Certificate.pdf"
)

OUTPUT_DIR = Path("data/processed")


def main():

    # Check whether PDF exists
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    print("Initializing Docling...")

    # Initialize converter
    converter = DocumentConverter()

    print("Converting PDF...")

    result = converter.convert(
        PDF_PATH,
        raises_on_error=False,
        max_num_pages=300,
        max_file_size=20 * 1024 * 1024
    )

    print(f"Status: {result.status.value}")

    if result.status.value not in {
        "success",
        "partial_success"
    }:
        for error in result.errors:
            print(error)

        raise RuntimeError("PDF conversion failed")

    # Get structured document
    document = result.document

    # Export as Markdown
    markdown = document.export_to_markdown()

    # Create output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save extracted content
    output_file = OUTPUT_DIR / f"{PDF_PATH.stem}.md"

    output_file.write_text(
        markdown,
        encoding="utf-8"
    )

    print("\nPDF successfully processed!")
    print(f"Pages: {len(document.pages)}")
    print(f"Tables: {len(document.tables)}")
    print(f"Characters: {len(markdown)}")
    print(f"Saved: {output_file}")

    print("\n--- EXTRACTED CONTENT ---\n")
    print(markdown[:2000])


if __name__ == "__main__":
    main()
