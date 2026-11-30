
import argparse
import json
import re
import tempfile

from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
NORMALIZED_DIR = PROJECT_ROOT / "data" / "normalized"


# Matches standalone monetary values such as:
# $2,610,800
# $(16,900)
# 1,900,300
STANDALONE_FINANCIAL_VALUE_PATTERN = re.compile(
    r"^\s*\(?\$?\s*[\d,]+(?:\.\d+)?\)?\s*$"
)

RETAINED_EARNINGS_PATTERN = re.compile(
    r"\bRETAINED\s+EARNINGS\b",
    re.IGNORECASE,
)


def load_json(file_path: Path) -> dict[str, Any]:
    """Load a JSON file using UTF-8 encoding."""

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json_atomic(
    data: dict[str, Any],
    output_path: Path,
) -> None:
    """
    Save JSON atomically.

    The temporary file is written first and then replaced,
    reducing the chance of leaving a partially written output.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as temporary_file:

            json.dump(
                data,
                temporary_file,
                indent=2,
                ensure_ascii=False,
            )

            temporary_file.write("\n")
            temporary_path = Path(temporary_file.name)

        temporary_path.replace(output_path)

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def get_latest_processed_json() -> Path:
    """Return the most recently modified processed JSON file."""

    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"Processed directory does not exist: {PROCESSED_DIR}"
        )

    json_files = list(PROCESSED_DIR.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"No processed JSON files found in: {PROCESSED_DIR}"
        )

    return max(
        json_files,
        key=lambda path: path.stat().st_mtime,
    )


def get_table_provenance(table: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract page-level provenance from a Docling table."""

    provenance = []

    for item in table.get("prov", []):
        if not isinstance(item, dict):
            continue

        provenance.append({
            "page_no": item.get("page_no"),
            "bbox": item.get("bbox"),
        })

    return provenance


def get_cell_text(cell: dict[str, Any] | None) -> str:
    """Safely extract cell text."""

    if not isinstance(cell, dict):
        return ""

    value = cell.get("text", "")

    if value is None:
        return ""

    return str(value)


def get_cell_coordinates(
    cell: dict[str, Any],
    current_row: int,
    current_col: int,
) -> dict[str, int]:
    """
    Resolve the original anchor coordinates of a Docling grid cell.

    Docling may repeat merged-cell metadata across multiple grid
    positions. The start offsets identify the actual anchor.
    """

    start_row = cell.get(
        "start_row_offset_idx",
        current_row,
    )

    start_col = cell.get(
        "start_col_offset_idx",
        current_col,
    )

    end_row = cell.get(
        "end_row_offset_idx",
        start_row + 1,
    )

    end_col = cell.get(
        "end_col_offset_idx",
        start_col + 1,
    )

    return {
        "start_row": int(start_row),
        "start_col": int(start_col),
        "end_row": int(end_row),
        "end_col": int(end_col),
    }


def normalize_grid_cell(
    cell: dict[str, Any] | None,
    row_index: int,
    col_index: int,
) -> dict[str, Any]:

    if cell is None:
        return {
            "row": row_index,
            "col": col_index,
            "text": "",
            "is_missing": True,
            "is_anchor": False,
            "covered_by": None,
            "row_span": 1,
            "col_span": 1,
            "column_header": False,
            "row_header": False,
            "row_section": False,
            "fillable": False,
            "bbox": None,
            "raw_cell": None,
        }

    coordinates = get_cell_coordinates(
        cell,
        row_index,
        col_index,
    )

    anchor_row = coordinates["start_row"]
    anchor_col = coordinates["start_col"]

    is_anchor = (
        row_index == anchor_row
        and col_index == anchor_col
    )

    covered_by = None

    if not is_anchor:
        covered_by = {
            "row": anchor_row,
            "col": anchor_col,
        }

    return {
        "row": row_index,
        "col": col_index,
        "text": get_cell_text(cell),
        "is_missing": False,
        "is_anchor": is_anchor,
        "covered_by": covered_by,
        "row_span": cell.get("row_span", 1),
        "col_span": cell.get("col_span", 1),
        "column_header": cell.get("column_header", False),
        "row_header": cell.get("row_header", False),
        "row_section": cell.get("row_section", False),
        "fillable": cell.get("fillable", False),
        "bbox": cell.get("bbox"),
        "raw_cell": cell,
    }


def normalize_table(
    table: dict[str, Any],
    table_index: int,
) -> dict[str, Any]:
    """Normalize one Docling table without changing its meaning."""

    table_data = table.get("data", {})

    num_rows = table_data.get("num_rows", 0)
    num_cols = table_data.get("num_cols", 0)

    source_grid = table_data.get("grid", [])
    raw_table_cells = table_data.get("table_cells", [])

    normalized_grid = []
    anchor_cells = []
    missing_positions = []

    anchor_coordinates_seen = set()

    empty_anchor_cells = 0
    merged_cells = 0

    for row_index in range(num_rows):
        normalized_row = []

        source_row = (
            source_grid[row_index]
            if row_index < len(source_grid)
            else []
        )

        for col_index in range(num_cols):
            source_cell = (
                source_row[col_index]
                if col_index < len(source_row)
                else None
            )

            normalized_cell = normalize_grid_cell(
                source_cell,
                row_index,
                col_index,
            )

            normalized_row.append(normalized_cell)

            if normalized_cell["is_missing"]:
                missing_positions.append({
                    "row": row_index,
                    "col": col_index,
                })
                continue

            if not normalized_cell["is_anchor"]:
                continue

            anchor_key = (
                row_index,
                col_index,
            )

            if anchor_key in anchor_coordinates_seen:
                continue

            anchor_coordinates_seen.add(anchor_key)

            anchor_cells.append(normalized_cell)

            if not normalized_cell["text"].strip():
                empty_anchor_cells += 1

            if (
                normalized_cell["row_span"] > 1
                or normalized_cell["col_span"] > 1
            ):
                merged_cells += 1

        normalized_grid.append(normalized_row)

    provenance = get_table_provenance(table)

    return {
        "table_index": table_index,
        "label": table.get("label"),
        "dimensions": {
            "rows": num_rows,
            "cols": num_cols,
        },
        "pages": sorted({
            item["page_no"]
            for item in provenance
            if item.get("page_no") is not None
        }),
        "provenance": provenance,

        # Every positional grid location is retained.
        "grid": normalized_grid,

        # Only original anchor cells are listed here.
        "anchor_cells": anchor_cells,

        # Keep Docling's original cell collection separately.
        "raw_table_cells": raw_table_cells,

        "statistics": {
            "grid_positions": num_rows * num_cols,
            "anchor_cells": len(anchor_cells),
            "empty_anchor_cells": empty_anchor_cells,
            "merged_cells": merged_cells,
            "missing_grid_positions": len(missing_positions),
        },

        "missing_positions": missing_positions,
    }


def classify_financial_text(text: str) -> str | None:
    """
    Identify standalone financial text that may need separate handling.

    This deliberately does not infer which table the text belongs to.
    """

    cleaned_text = text.strip()

    if not cleaned_text:
        return None

    if RETAINED_EARNINGS_PATTERN.search(cleaned_text):
        return "continuation_candidate"

    if STANDALONE_FINANCIAL_VALUE_PATTERN.fullmatch(cleaned_text):
        return "standalone_financial_value"

    return None


def extract_text_provenance(
    text_record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Preserve page, bounding-box and character-span information."""

    provenance = []

    for item in text_record.get("prov", []):
        if not isinstance(item, dict):
            continue

        provenance.append({
            "page_no": item.get("page_no"),
            "bbox": item.get("bbox"),
            "charspan": item.get("charspan"),
        })

    return provenance


def extract_financial_text_records(
    document_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Extract relevant standalone financial text records.

    These records are kept separate from tables because Docling
    identified them under document_data['texts'], not table grids.
    """

    continuation_records = []

    for text_index, text_record in enumerate(
        document_data.get("texts", [])
    ):

        if not isinstance(text_record, dict):
            continue

        text = str(text_record.get("text", "") or "")
        original_text = str(text_record.get("orig", text) or "")

        record_type = classify_financial_text(text)

        if record_type is None:
            continue

        provenance = extract_text_provenance(text_record)

        pages = sorted({
            item["page_no"]
            for item in provenance
            if item.get("page_no") is not None
        })

        continuation_records.append({
            "source_text_index": text_index,
            "self_ref": text_record.get("self_ref"),
            "parent": text_record.get("parent"),
            "content_layer": text_record.get("content_layer"),
            "label": text_record.get("label"),

            "record_type": record_type,

            "text": text,
            "original_text": original_text,

            "pages": pages,
            "provenance": provenance,

            # No table relationship is inferred automatically.
            "continuation_of_table": None,

            # Financial values and column mappings require verification.
            "needs_verification": True,
        })

    return continuation_records


def normalize_document_tables(
    document_data: dict[str, Any],
) -> dict[str, Any]:
    """Normalize tables and preserve standalone financial text."""

    normalized_tables = []

    for table_index, table in enumerate(
        document_data.get("tables", [])
    ):

        normalized_tables.append(
            normalize_table(
                table,
                table_index,
            )
        )

    continuation_records = extract_financial_text_records(
        document_data
    )

    return {
        "schema_name": "FinSightNormalizedDocument",
        "source_schema_name": document_data.get("schema_name"),
        "source_version": document_data.get("version"),
        "document_id": document_data.get("name"),

        "table_count": len(normalized_tables),
        "tables": normalized_tables,

        "continuation_record_count": len(continuation_records),
        "continuation_records": continuation_records,
    }


def print_summary(normalized_data: dict[str, Any]) -> None:
    """Print a readable normalization summary."""

    print("\nTABLE NORMALIZATION SUMMARY")
    print("=" * 70)

    print(f"Document: {normalized_data.get('document_id')}")
    print(f"Tables: {normalized_data['table_count']}")

    for table in normalized_data["tables"]:
        stats = table["statistics"]
        dimensions = table["dimensions"]

        print(f"\nTABLE {table['table_index'] + 1}")
        print(
            f"Dimensions: "
            f"{dimensions['rows']} x {dimensions['cols']}"
        )
        print(f"Pages: {table['pages']}")
        print(f"Grid positions: {stats['grid_positions']}")
        print(f"Anchor cells: {stats['anchor_cells']}")
        print(f"Empty anchor cells: {stats['empty_anchor_cells']}")
        print(f"Merged cells: {stats['merged_cells']}")
        print(
            f"Missing grid positions: "
            f"{stats['missing_grid_positions']}"
        )

    print("\nSTANDALONE FINANCIAL TEXT RECORDS")
    print("=" * 70)

    print(
        f"Records: "
        f"{normalized_data['continuation_record_count']}"
    )

    for record in normalized_data["continuation_records"]:
        print(
            f"\nText index: {record['source_text_index']}"
        )
        print(f"Type: {record['record_type']}")
        print(f"Pages: {record['pages']}")
        print(f"Text: {record['text']}")
        print(
            f"Needs verification: "
            f"{record['needs_verification']}"
        )

    print("\nNormalization completed.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize Docling financial tables and text records."
    )

    parser.add_argument(
        "--input",
        type=Path,
        help="Path to a Docling JSON file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output JSON path.",
    )

    args = parser.parse_args()

    input_path = (
        args.input.resolve()
        if args.input
        else get_latest_processed_json()
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input JSON file not found: {input_path}"
        )

    document_data = load_json(input_path)

    normalized_data = normalize_document_tables(
        document_data
    )

    document_id = (
        normalized_data.get("document_id")
        or input_path.stem
    )

    output_path = (
        args.output.resolve()
        if args.output
        else NORMALIZED_DIR / f"{document_id}_tables.json"
    )

    save_json_atomic(
        normalized_data,
        output_path,
    )

    print_summary(normalized_data)

    print(f"\nInput: {input_path}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
