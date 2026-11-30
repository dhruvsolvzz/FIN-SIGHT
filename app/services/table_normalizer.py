
import argparse
import json
import logging
import re
import tempfile

from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
NORMALIZED_DIR = PROJECT_ROOT / "data" / "normalized"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Financial text classification patterns
# ---------------------------------------------------------------------

STANDALONE_FINANCIAL_VALUE_PATTERN = re.compile(
    r"""
    ^\s*
    (?:
        \$\s*\(\s*[\d,]+(?:\.\d+)?\s*\)
        |
        \(\s*\$?\s*[\d,]+(?:\.\d+)?\s*\)
        |
        \$?\s*[\d,]+(?:\.\d+)?
    )
    \s*$
    """,
    re.VERBOSE,
)


RETAINED_EARNINGS_PATTERN = re.compile(
    r"\bRETAINED\s+EARNINGS\b",
    re.IGNORECASE,
)

REPORT_TITLE_PATTERN = re.compile(
    r"^\s*ANY\s+JPA\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------
# File handling
# ---------------------------------------------------------------------

def load_json(file_path: Path) -> dict[str, Any]:
    """Load a JSON document from disk."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input JSON file does not exist: {file_path}"
        )

    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {file_path}: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            "Expected the Docling JSON root to be an object."
        )

    return data


def get_latest_processed_json() -> Path:
    """Find the most recently modified Docling JSON file."""

    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"Processed directory does not exist: {PROCESSED_DIR}"
        )

    json_files = list(PROCESSED_DIR.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found in {PROCESSED_DIR}"
        )

    return max(
        json_files,
        key=lambda path: path.stat().st_mtime,
    )


def save_json_atomic(
    data: dict[str, Any],
    output_path: Path,
) -> None:
    """
    Write JSON atomically.

    A temporary file is created in the destination directory.
    os.replace semantics are provided by Path.replace().
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            prefix=f"{output_path.stem}_",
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

    except OSError:
        logger.exception(
            "Failed to write normalized JSON: %s",
            output_path,
        )
        raise

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def get_cell_text(
    cell: dict[str, Any] | None,
) -> str:
    """Safely extract text from a Docling grid cell."""

    if not isinstance(cell, dict):
        return ""

    value = cell.get("text")

    if value is None:
        return ""

    return str(value)


def get_table_provenance(
    table: dict[str, Any],
) -> list[dict[str, Any]]:
    """Preserve table page and bounding-box provenance."""

    provenance = []

    for item in table.get("prov", []):
        if not isinstance(item, dict):
            continue

        provenance.append({
            "page_no": item.get("page_no"),
            "bbox": item.get("bbox"),
        })

    return provenance


def get_cell_coordinates(
    cell: dict[str, Any],
    current_row: int,
    current_col: int,
) -> dict[str, int]:
    """
    Get the original anchor coordinates of a grid cell.

    Docling can repeat merged-cell metadata across multiple
    positions. Start offsets identify the anchor cell.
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


# ---------------------------------------------------------------------
# Table normalization
# ---------------------------------------------------------------------

def normalize_grid_cell(
    cell: dict[str, Any] | None,
    row_index: int,
    col_index: int,
) -> dict[str, Any]:
    """
    Normalize one grid position.

    Preserves:
    - Original text
    - Cell coordinates
    - Merged-cell information
    - Header flags
    - Bounding box
    - Original Docling cell data
    """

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
    """Normalize a single Docling table."""

    table_data = table.get("data", {})

    num_rows = table_data.get("num_rows", 0)
    num_cols = table_data.get("num_cols", 0)

    if (
        not isinstance(num_rows, int)
        or not isinstance(num_cols, int)
        or num_rows < 0
        or num_cols < 0
    ):
        raise ValueError(
            f"Invalid dimensions for table {table_index}."
        )

    source_grid = table_data.get("grid", [])
    raw_table_cells = table_data.get("table_cells", [])

    if not isinstance(source_grid, list):
        raise ValueError(
            f"Invalid grid structure in table {table_index}."
        )

    normalized_grid = []
    anchor_cells = []
    missing_positions = []

    anchor_coordinates_seen: set[tuple[int, int]] = set()

    empty_anchor_cells = 0
    merged_cells = 0

    for row_index in range(num_rows):

        source_row = (
            source_grid[row_index]
            if row_index < len(source_grid)
            else []
        )

        if not isinstance(source_row, list):
            source_row = []

        normalized_row = []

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

    pages = sorted({
        item["page_no"]
        for item in provenance
        if item.get("page_no") is not None
    })

    return {
        "table_index": table_index,
        "label": table.get("label"),

        "dimensions": {
            "rows": num_rows,
            "cols": num_cols,
        },

        "pages": pages,
        "provenance": provenance,

        "grid": normalized_grid,
        "anchor_cells": anchor_cells,

        # Preserve the original Docling cell collection.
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


# ---------------------------------------------------------------------
# Standalone financial text extraction
# ---------------------------------------------------------------------

def classify_financial_text(
    text: str,
) -> str | None:
    """
    Classify standalone financial text.

    The classifier is intentionally conservative:
    - Report titles are excluded.
    - Retained earnings lines are candidates.
    - Standalone monetary values are retained.
    - Unknown text is ignored.
    """

    cleaned_text = text.strip()

    if not cleaned_text:
        return None

    # Do not treat report titles as financial data.
    if REPORT_TITLE_PATTERN.search(cleaned_text):
        return None

    # Retained earnings lines may be continuations of tables.
    if RETAINED_EARNINGS_PATTERN.search(cleaned_text):
        return "continuation_candidate"

    # Standalone financial values have no known column context.
    if STANDALONE_FINANCIAL_VALUE_PATTERN.fullmatch(cleaned_text):
        return "standalone_financial_value"

    return None


def extract_text_provenance(
    text_record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Preserve page, bounding-box and character-span metadata."""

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
    Extract standalone financial text from Docling's texts collection.

    These records are NOT merged into table grids.
    Their table relationships remain unknown until verified.
    """

    continuation_records = []

    text_records = document_data.get("texts", [])

    if not isinstance(text_records, list):
        raise ValueError(
            "Expected Docling document 'texts' to be a list."
        )

    for text_index, text_record in enumerate(text_records):

        if not isinstance(text_record, dict):
            continue

        text = str(
            text_record.get("text") or ""
        )

        original_text = str(
            text_record.get("orig") or text
        )

        record_type = classify_financial_text(text)

        if record_type is None:
            continue

        provenance = extract_text_provenance(
            text_record
        )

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

            # Explicitly unknown; do not guess.
            "continuation_of_table": None,

            "needs_verification": True,
        })

    return continuation_records


# ---------------------------------------------------------------------
# Document normalization
# ---------------------------------------------------------------------

def normalize_document_tables(
    document_data: dict[str, Any],
) -> dict[str, Any]:
    """Normalize all tables and standalone financial text."""

    source_tables = document_data.get("tables", [])

    if not isinstance(source_tables, list):
        raise ValueError(
            "Expected Docling document 'tables' to be a list."
        )

    normalized_tables = []

    for table_index, table in enumerate(source_tables):

        if not isinstance(table, dict):
            logger.warning(
                "Skipping invalid table at index %s.",
                table_index,
            )
            continue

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


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_normalized_document(
    normalized_data: dict[str, Any],
) -> None:
    """
    Validate structural invariants.

    This does not prove that OCR or table extraction is semantically
    correct. It checks consistency of the normalized representation.
    """

    for table in normalized_data["tables"]:

        table_index = table["table_index"]

        rows = table["dimensions"]["rows"]
        cols = table["dimensions"]["cols"]

        grid = table["grid"]
        stats = table["statistics"]

        if len(grid) != rows:
            raise ValueError(
                f"Table {table_index}: row count mismatch."
            )

        for row_index, row in enumerate(grid):

            if len(row) != cols:
                raise ValueError(
                    f"Table {table_index}, row {row_index}: "
                    "column count mismatch."
                )

        if stats["grid_positions"] != rows * cols:
            raise ValueError(
                f"Table {table_index}: grid position count mismatch."
            )

        if (
            stats["missing_grid_positions"]
            != len(table["missing_positions"])
        ):
            raise ValueError(
                f"Table {table_index}: missing position count mismatch."
            )

        for cell in table["anchor_cells"]:

            if not cell["is_anchor"]:
                raise ValueError(
                    f"Table {table_index}: non-anchor found "
                    "inside anchor_cells."
                )

        for row_index, row in enumerate(grid):

            for col_index, cell in enumerate(row):

                if cell["is_missing"]:
                    continue

                if cell["is_anchor"]:
                    continue

                covered_by = cell["covered_by"]

                if not isinstance(covered_by, dict):
                    raise ValueError(
                        f"Table {table_index}, position "
                        f"({row_index}, {col_index}): "
                        "covered cell has no anchor reference."
                    )

                anchor_row = covered_by["row"]
                anchor_col = covered_by["col"]

                if not (
                    0 <= anchor_row < rows
                    and 0 <= anchor_col < cols
                ):
                    raise ValueError(
                        f"Table {table_index}: invalid merged-cell "
                        "anchor reference."
                    )

                anchor_cell = grid[anchor_row][anchor_col]

                if not anchor_cell["is_anchor"]:
                    raise ValueError(
                        f"Table {table_index}: merged-cell reference "
                        "does not point to an anchor."
                    )

    for record in normalized_data["continuation_records"]:

        if record["continuation_of_table"] is not None:
            raise ValueError(
                "Unverified continuation records must not have "
                "an inferred table relationship."
            )

        if record["needs_verification"] is not True:
            raise ValueError(
                "Financial text records must remain flagged "
                "for verification."
            )


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def print_summary(
    normalized_data: dict[str, Any],
) -> None:
    """Print normalization and validation results."""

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

    records = normalized_data["continuation_records"]

    print(f"Records: {len(records)}")

    for record in records:

        print(
            f"\nText index: "
            f"{record['source_text_index']}"
        )

        print(f"Type: {record['record_type']}")
        print(f"Pages: {record['pages']}")
        print(f"Text: {record['text']}")

        print(
            f"Needs verification: "
            f"{record['needs_verification']}"
        )

    print("\nVALIDATION")
    print("=" * 70)
    print("Structural validation: PASSED")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main() -> None:

    argument_parser = argparse.ArgumentParser(
        description=(
            "Normalize Docling financial tables and "
            "standalone financial text."
        )
    )

    argument_parser.add_argument(
        "--input",
        type=Path,
        help="Path to a Docling JSON file.",
    )

    argument_parser.add_argument(
        "--output",
        type=Path,
        help="Optional normalized JSON output path.",
    )

    args = argument_parser.parse_args()

    input_path = (
        args.input.resolve()
        if args.input
        else get_latest_processed_json()
    )

    document_data = load_json(input_path)

    normalized_data = normalize_document_tables(
        document_data
    )

    # Validate before writing anything to the destination.
    validate_normalized_document(
        normalized_data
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
