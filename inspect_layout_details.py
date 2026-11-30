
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


PDF_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "uploads"
    / "sample_report.pdf"
)


def main():

    options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
    )

    options.table_structure_options.mode = (
        TableFormerMode.ACCURATE
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=options
            )
        }
    )

    print("Converting PDF...")
    result = converter.convert(PDF_PATH)

    document = result.document

    print("\nSTATUS:", result.status)
    print("TOTAL PAGES:", len(document.pages))

    # ------------------------------------------
    # 1. INSPECT TABLE PROVENANCE
    # ------------------------------------------

    print("\n" + "=" * 65)
    print("TABLE PROVENANCE")
    print("=" * 65)

    for index, table in enumerate(document.tables, start=1):

        print(f"\nTABLE {index}")

        provenance = getattr(table, "prov", None) or []

        if not provenance:
            print("No table provenance available.")

        for prov in provenance:
            print(
                "Page:",
                getattr(prov, "page_no", "Unknown")
            )

        print("\nTABLE CONTENT:")

        print(
            table.export_to_markdown(doc=document)
        )

    # ------------------------------------------
    # 2. INSPECT CONTINUATION PAGES
    # ------------------------------------------

    continuation_pages = {5, 7, 9}

    print("\n" + "=" * 65)
    print("CONTINUATION PAGE CONTENT")
    print("=" * 65)

    for page_number in sorted(continuation_pages):

        print(f"\nPAGE {page_number}")
        print("-" * 50)

        found = False

        for item in document.texts:

            provenance = getattr(item, "prov", None) or []

            for prov in provenance:

                if prov.page_no == page_number:

                    found = True

                    print("Label:", item.label)
                    print("Text:", item.text)

        if not found:
            print("No text elements found.")

    # ------------------------------------------
    # 3. INSPECT ALL TEXT ELEMENTS PER PAGE
    # ------------------------------------------

    print("\n" + "=" * 65)
    print("TEXT ELEMENT SUMMARY")
    print("=" * 65)

    for page_number in range(1, 10):

        items = []

        for item in document.texts:

            provenance = getattr(item, "prov", None) or []

            if any(
                prov.page_no == page_number
                for prov in provenance
            ):
                items.append(item)

        print(
            f"Page {page_number}: {len(items)} text elements"
        )


if __name__ == "__main__":
    main()
