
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

    result = converter.convert(PDF_PATH)
    document = result.document

    # ==========================================
    # 1. INSPECT INTERNAL TABLE CELL STRUCTURE
    # ==========================================

    for table_index, table in enumerate(
        document.tables,
        start=1
    ):

        print("\n" + "=" * 70)
        print(f"TABLE {table_index}")
        print("=" * 70)

        data = table.data

        print("Rows:", data.num_rows)
        print("Columns:", data.num_cols)
        print("Total cells:", len(data.table_cells))

        for cell in data.table_cells:

            print(
                f"\nCell: {cell.text!r}"
            )

            print(
                "Row:",
                cell.start_row_offset_idx,
                "to",
                cell.end_row_offset_idx,
            )

            print(
                "Column:",
                cell.start_col_offset_idx,
                "to",
                cell.end_col_offset_idx,
            )

            print(
                "Row header:",
                cell.row_header,
            )

            print(
                "Column header:",
                cell.column_header,
            )

    # ==========================================
    # 2. INSPECT CONTINUATION PAGE COORDINATES
    # ==========================================

    print("\n" + "=" * 70)
    print("CONTINUATION PAGE ELEMENTS")
    print("=" * 70)

    for item in document.texts:

        for prov in item.prov:

            if prov.page_no in {5, 7, 9}:

                print("\nPage:", prov.page_no)
                print("Label:", item.label)
                print("Text:", repr(item.text))
                print("Bounding box:", prov.bbox)


if __name__ == "__main__":
    main()
