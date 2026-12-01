
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)


# --------------------------------------------------
# PDF PATH
# --------------------------------------------------

PDF_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "uploads"
    / "sample_report.pdf"
)


# --------------------------------------------------
# INSPECT DOCLING RESULT
# --------------------------------------------------

def inspect_result(name, result):
    document = result.document

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("Status:", result.status)
    print("Pages:", len(document.pages))
    print("Text elements:", len(document.texts))
    print("Tables:", len(document.tables))
    print("Pictures:", len(document.pictures))

    # Count text elements on each page
    page_counts = {}

    for item in document.texts:
        for prov in item.prov:
            page = prov.page_no
            page_counts[page] = page_counts.get(page, 0) + 1

    print("\nText elements per page:")

    for page in sorted(document.pages):
        print(f"Page {page}: {page_counts.get(page, 0)}")

    # Print extracted tables
    for index, table in enumerate(document.tables):
        print(f"\nTABLE {index + 1}")
        print("-" * 50)
        print(table.export_to_markdown())


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    # ==============================================
    # EXPERIMENT A: NATIVE TEXT EXTRACTION
    # ==============================================

    print("\nRunning native text extraction...")

    native_options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=False,
        force_backend_text=True,
    )

    native_converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=native_options
            )
        },
    )

    native_result = native_converter.convert(PDF_PATH)

    inspect_result(
        "EXPERIMENT A: NATIVE TEXT",
        native_result,
    )

    # ==============================================
    # EXPERIMENT B: LAYOUT + TABLE EXTRACTION
    # ==============================================

    print("\nRunning layout and table extraction...")

    layout_options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
    )

    layout_options.table_structure_options.mode = (
        TableFormerMode.ACCURATE
    )

    layout_converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=layout_options
            )
        },
    )

    layout_result = layout_converter.convert(PDF_PATH)

    inspect_result(
        "EXPERIMENT B: LAYOUT + TABLES",
        layout_result,
    )


if __name__ == "__main__":
    main()
