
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

    for table_index, table in enumerate(
        document.tables,
        start=1,
    ):

        data = table.data

        print("\n" + "=" * 80)
        print(f"TABLE {table_index}")
        print("=" * 80)

        print(
            f"Dimensions: {data.num_rows} rows x "
            f"{data.num_cols} columns"
        )

        # Initialize an empty matrix.
        matrix = [
            ["EMPTY" for _ in range(data.num_cols)]
            for _ in range(data.num_rows)
        ]

        # Store each cell at its starting position.
        for cell in data.table_cells:

            row = cell.start_row_offset_idx
            col = cell.start_col_offset_idx

            row_span = (
                cell.end_row_offset_idx
                - cell.start_row_offset_idx
            )

            col_span = (
                cell.end_col_offset_idx
                - cell.start_col_offset_idx
            )

            value = cell.text.strip() or "EMPTY"

            matrix[row][col] = (
                f"{value} "
                f"[rowspan={row_span}, colspan={col_span}]"
            )

        # Print the matrix.
        for row_index, row in enumerate(matrix):

            print(f"\nROW {row_index}")

            for col_index, value in enumerate(row):

                print(
                    f"  COLUMN {col_index}: {value}"
                )


if __name__ == "__main__":
    main()
