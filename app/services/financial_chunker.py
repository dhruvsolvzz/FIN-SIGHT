
import argparse
import json
import re

from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from app.schemas.chunk import (
    ChunkedDocument,
    ChunkNormalization,
    ChunkSource,
    FinancialChunk,
    FinancialColumnValue,
    FinancialTableContext,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

NORMALIZED_DIR = PROJECT_ROOT / "data" / "normalized"
CHUNKED_DIR = PROJECT_ROOT / "data" / "chunked"


# =========================================================
# VERIFIED DOCUMENT-SPECIFIC RECONSTRUCTIONS
# =========================================================

VERIFIED_RECONSTRUCTIONS = {
    # Balance Sheet: Prepaid + Expenses
    (1, 8): {
        "normalized_label": "Prepaid Expenses",
        "source_rows": [8, 9],
        "original_fragments": ["Prepaid", "Expenses"],
        "reason": "Verified label split across two source rows.",
    },

    # Balance Sheet: Retained + Earnings
    (1, 18): {
        "normalized_label": "Retained Earnings",
        "source_rows": [18, 19],
        "original_fragments": ["Retained", "Earnings"],
        "reason": "Verified label split across two source rows.",
    },

    # Cash Activity: 17,50 + 0
    (0, 12): {
        "normalized_label": "Prepaid Expenses",
        "normalized_value": "17,500",
        "source_rows": [12, 13],
        "original_fragments": ["17,50", "0"],
        "reason": "Verified numeric value split across two source rows.",
    },

    # Cash Activity: CASH, + End of Year
    (0, 18): {
        "normalized_label": "CASH, End of Year",
        "source_rows": [18, 19],
        "original_fragments": ["End of Year", "CASH,"],
        "reason": (
            "Verified label split across two Docling rows. "
            "Original document text confirms CASH, End of Year."
        ),
    },
}


# =========================================================
# VERIFIED TABLE TITLES
# =========================================================

TABLE_TITLES = {
    0: "Statement of Cash Activity",
    1: "Balance Sheet",
    2: "Income and Changes in Retained Earnings",
    3: "Liability Program",
    4: "Workers' Compensation Program",
}


# =========================================================
# GENERAL HELPERS
# =========================================================

def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON document."""

    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json_atomic(
    data: dict[str, Any],
    output_path: Path,
) -> None:
    """
    Save JSON atomically.

    Prevents partially written output files if serialization fails.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def stable_chunk_id(
    document_id: str,
    identifier: str,
) -> str:
    """
    Generate deterministic UUIDs.

    Reprocessing the same document and source row produces
    the same chunk ID.
    """

    value = f"finsight:{document_id}:{identifier}"

    return str(
        uuid5(NAMESPACE_URL, value)
    )


def clean_text(value: Any) -> str:
    """Convert extracted values into clean strings."""

    if value is None:
        return ""

    return str(value).strip()


def is_numeric_financial_value(value: str) -> bool:
    """
    Conservative financial-number check.

    Does not convert strings to numeric values.
    """

    if not value:
        return False

    cleaned = (
        value
        .replace(",", "")
        .replace("$", "")
        .strip()
    )

    if cleaned in {"-", "—"}:
        return False

    cleaned = (
        cleaned
        .replace("(", "")
        .replace(")", "")
    )

    return bool(
        re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            cleaned,
        )
    )


def is_section_label(label: str) -> bool:
    """Identify accounting section headings."""

    if not label:
        return False

    known_sections = {
        "RECEIPTS:",
        "PAYMENTS:",
        "ASSETS",
        "LIABILITIES AND EQUITY",
        "LIABILITIES:",
        "EQUITY:",
        "REVENUES:",
        "EXPENSES:",
    }

    return label.strip().upper() in known_sections


def is_punctuation_only(label: str) -> bool:
    """Identify punctuation-only extraction artifacts."""

    if not label:
        return False

    return bool(
        re.fullmatch(
            r"[\W_]+",
            label,
            flags=re.UNICODE,
        )
    )


def is_text_only_row(
    cells: list[dict[str, Any]],
) -> bool:
    """Check whether a row contains exactly one nonempty cell."""

    nonempty = [
        clean_text(cell.get("text"))
        for cell in cells
        if clean_text(cell.get("text"))
    ]

    return len(nonempty) == 1


# =========================================================
# TABLE ACCESS
# =========================================================

def get_grid_rows(
    table: dict[str, Any],
) -> list[list[dict[str, Any]]]:
    """Retrieve and validate the normalized table grid."""

    grid = table.get("grid", [])

    if not isinstance(grid, list):
        raise ValueError(
            "Table grid must be a list."
        )

    rows = []

    for row in grid:

        if not isinstance(row, list):
            raise ValueError(
                "Every grid row must be a list."
            )

        rows.append(row)

    return rows


def get_row_cells(
    row: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return cells ordered by column."""

    return sorted(
        row,
        key=lambda cell: cell.get("col", 0),
    )


def get_cell_text(
    row: list[dict[str, Any]],
    column_index: int,
) -> str:
    """Retrieve text from a specific column."""

    for cell in row:

        if cell.get("col") == column_index:
            return clean_text(
                cell.get("text")
            )

    return ""


# =========================================================
# RAW CELL EXTRACTION
# =========================================================

def normalize_row_indices(
    row_indices: int | list[int],
) -> list[int]:
    """
    Normalize one or multiple source row indices.

    Removes duplicates while preserving order.
    """

    if isinstance(row_indices, int):
        row_indices = [row_indices]

    if not isinstance(row_indices, list):
        raise TypeError(
            "row_indices must be an integer or list of integers."
        )

    normalized = []

    for row_index in row_indices:

        if (
            not isinstance(row_index, int)
            or isinstance(row_index, bool)
        ):
            raise TypeError(
                "Every source row index must be an integer."
            )

        if row_index not in normalized:
            normalized.append(row_index)

    return normalized


def get_raw_cells(
    table: dict[str, Any],
    row_indices: int | list[int],
) -> list[dict[str, Any]]:
    """
    Retrieve complete normalized grid cells.

    Uses the normalized grid because it contains explicit
    row and column coordinates.

    Preserves:
    - Original extracted text
    - Empty cell positions
    - Bounding boxes
    - Merged-cell metadata
    - Nested raw_cell data
    """

    requested_rows = normalize_row_indices(
        row_indices
    )

    grid = get_grid_rows(table)

    result = []

    for row_index in requested_rows:

        if row_index < 0 or row_index >= len(grid):
            raise IndexError(
                f"Requested row {row_index} does not exist "
                f"in table {table.get('table_index')}."
            )

        row_cells = get_row_cells(
            grid[row_index]
        )

        for cell in row_cells:

            if not isinstance(cell, dict):
                continue

            result.append(
                dict(cell)
            )

    return result


# =========================================================
# TABLE HEADER EXTRACTION
# =========================================================

def extract_column_headers(
    table: dict[str, Any],
) -> dict[int, str]:
    """
    Extract column headers.

    Table 0: No explicit header.
    Table 1: Header at row 0.
    Tables 2, 3, 4: Header at row 1.

    Tables 3 and 4 also contain merged group headings.
    """

    rows = get_grid_rows(table)

    if not rows:
        return {}

    table_index = table.get("table_index")

    if table_index == 0:
        return {}

    header_row_index = (
        0 if table_index == 1 else 1
    )

    if header_row_index >= len(rows):
        return {}

    headers = {}

    for cell in rows[header_row_index]:

        col = cell.get("col")
        text = clean_text(
            cell.get("text")
        )

        if col is None or not text:
            continue

        headers[col] = text

    # Apply merged group headers to claim-year tables.
    if table_index in {3, 4}:

        group_headers = {}

        for raw_cell in table.get(
            "raw_table_cells",
            [],
        ):

            if raw_cell.get(
                "start_row_offset_idx"
            ) != 0:
                continue

            text = clean_text(
                raw_cell.get("text")
            )

            if not text:
                continue

            start_col = raw_cell.get(
                "start_col_offset_idx"
            )

            end_col = raw_cell.get(
                "end_col_offset_idx"
            )

            if (
                start_col is None
                or end_col is None
            ):
                continue

            for col in range(start_col, end_col):
                group_headers[col] = text

        for col, header in list(headers.items()):

            group = group_headers.get(col)

            if group:
                headers[col] = (
                    f"{group} / {header}"
                )

    return headers


# =========================================================
# TABLE PROVENANCE
# =========================================================

def get_table_pages(
    table: dict[str, Any],
) -> list[int]:

    pages = table.get("pages", [])

    return sorted(
        {
            int(page)
            for page in pages
            if isinstance(page, (int, float))
            and not isinstance(page, bool)
        }
    )


def get_table_provenance(
    table: dict[str, Any],
) -> dict[str, Any]:

    return table.get(
        "provenance",
        {},
    )


def get_row_provenance(
    table: dict[str, Any],
    row_indices: int | list[int],
) -> dict[str, Any]:
    """
    Preserve provenance from all source rows.

    A reconstructed chunk includes both its primary row
    and its verified continuation row.
    """

    source_rows = normalize_row_indices(
        row_indices
    )

    raw_cells = get_raw_cells(
        table,
        source_rows,
    )

    cell_bboxes = []

    for cell in raw_cells:

        bbox = cell.get("bbox")

        if bbox:

            cell_bboxes.append(
                {
                    "row": cell.get("row"),
                    "col": cell.get("col"),
                    "bbox": bbox,
                }
            )

    return {
        "source_rows": source_rows,
        "cell_bboxes": cell_bboxes,
        "raw_cells": raw_cells,
    }


# =========================================================
# ROW INTERPRETATION
# =========================================================

def extract_row_label(
    row: list[dict[str, Any]],
) -> str:

    return get_cell_text(
        row,
        0,
    )


def extract_row_values(
    row: list[dict[str, Any]],
    column_headers: dict[int, str],
) -> list[FinancialColumnValue]:
    """
    Extract nonempty financial values.

    Original strings are preserved without numeric conversion.
    """

    values = []

    for cell in row:

        col = cell.get("col")

        if col is None or col == 0:
            continue

        raw_value = clean_text(
            cell.get("text")
        )

        if not raw_value:
            continue

        values.append(
            FinancialColumnValue(
                column_index=col,
                column_header=column_headers.get(col),
                raw_value=raw_value,
            )
        )

    return values


def find_adjacent_label_candidate(
    rows: list[list[dict[str, Any]]],
    row_index: int,
) -> list[str]:
    """
    Detect a possible label continuation.

    Section headings and punctuation artifacts are excluded.
    """

    if row_index + 1 >= len(rows):
        return []

    next_row = rows[row_index + 1]

    if not is_text_only_row(next_row):
        return []

    next_label = extract_row_label(
        next_row
    )

    if not next_label:
        return []

    if is_section_label(next_label):
        return []

    if is_punctuation_only(next_label):
        return []

    return [next_label]


# =========================================================
# FINANCIAL CHUNK CONTENT
# =========================================================

def build_chunk_content(
    table_title: str,
    section: str | None,
    parent_label: str | None,
    metric: str | None,
    values: list[FinancialColumnValue],
) -> str:
    """
    Build retrieval-ready financial text.

    Context order:
    Table -> Section -> Parent -> Metric -> Values.
    """

    lines = [
        f"Table: {table_title}",
    ]

    if section:
        lines.append(
            f"Section: {section}"
        )

    if parent_label:
        lines.append(
            f"Parent: {parent_label}"
        )

    if metric:
        lines.append(
            f"Metric: {metric}"
        )

    for value in values:

        header = (
            value.column_header
            or f"Column {value.column_index}"
        )

        lines.append(
            f"{header}: {value.raw_value}"
        )

    return "\n".join(lines)


# =========================================================
# TABLE ROW CHUNKING
# =========================================================

def create_table_chunks(
    document: dict[str, Any],
) -> list[FinancialChunk]:
    """
    Convert financial table rows into retrieval-ready chunks.

    Important behavior:
    - Section rows update section context.
    - Text-only parent headings are not emitted as chunks.
    - Parent headings apply to the next financial data row.
    - Verified reconstruction rules consume continuation rows.
    - All source cells are preserved in provenance.
    """

    document_id = document["document_id"]

    chunks = []

    for table in document.get("tables", []):

        table_index = table["table_index"]

        table_title = TABLE_TITLES.get(
            table_index,
            f"Table {table_index + 1}",
        )

        rows = get_grid_rows(table)

        headers = extract_column_headers(
            table
        )

        section = None
        parent_label = None

        skipped_rows = set()

        for row_index, row in enumerate(rows):

            if row_index in skipped_rows:
                continue

            cells = get_row_cells(row)

            label = extract_row_label(
                cells
            )

            values = extract_row_values(
                cells,
                headers,
            )

            # -------------------------------------------------
            # Ignore title/header rows.
            # -------------------------------------------------

            if table_index == 0:

                if row_index == 0:
                    continue

            elif table_index == 1:

                if row_index == 0:
                    continue

            elif table_index in {2, 3, 4}:

                if row_index in {0, 1}:
                    continue

            # -------------------------------------------------
            # Section rows establish accounting context.
            # -------------------------------------------------

            if is_section_label(label):

                section = label.rstrip(":")

                # A new section invalidates previous parent context.
                parent_label = None

                continue

            # -------------------------------------------------
            # Text-only rows can be parent headings.
            # -------------------------------------------------

            if label and not values:

                # Ignore punctuation-only extraction artifacts.
                if is_punctuation_only(label):
                    continue

                # Preserve this heading for the next data row.
                parent_label = label

                # Do not create an independent financial chunk.
                continue

            # -------------------------------------------------
            # Skip completely empty rows.
            # -------------------------------------------------

            if not label and not values:
                continue

            # -------------------------------------------------
            # Verified reconstruction lookup.
            # -------------------------------------------------

            reconstruction = VERIFIED_RECONSTRUCTIONS.get(
                (table_index, row_index)
            )

            normalized_label = None

            normalization = ChunkNormalization()

            review_reasons = []
            needs_review = False

            if reconstruction:

                normalized_label = reconstruction[
                    "normalized_label"
                ]

                source_rows = reconstruction[
                    "source_rows"
                ]

                if row_index not in source_rows:
                    raise ValueError(
                        f"Reconstruction for table {table_index}, "
                        f"row {row_index} does not include its "
                        "primary source row."
                    )

                # Preserve the reconstruction audit trail.
                normalization = ChunkNormalization(
                    applied=True,
                    reason=reconstruction["reason"],
                    source_rows=source_rows,
                    original_fragments=reconstruction.get(
                        "original_fragments",
                        [],
                    ),
                )

                # Mark verified continuation rows as consumed.
                for source_row in source_rows:

                    if source_row == row_index:
                        continue

                    if (
                        source_row < 0
                        or source_row >= len(rows)
                    ):
                        raise ValueError(
                            f"Invalid continuation row "
                            f"{source_row} in table {table_index}."
                        )

                    skipped_rows.add(
                        source_row
                    )

                # Apply the explicitly verified financial value.
                if "normalized_value" in reconstruction:

                    values = [
                        FinancialColumnValue(
                            column_index=1,
                            column_header=headers.get(1),
                            raw_value=reconstruction[
                                "normalized_value"
                            ],
                        )
                    ]

            else:

                candidates = find_adjacent_label_candidate(
                    rows,
                    row_index,
                )

                if candidates and values:

                    needs_review = True

                    review_reasons.append(
                        "Adjacent text-only row may be a split label "
                        "or extraction artifact."
                    )

                if not label and values:

                    needs_review = True

                    review_reasons.append(
                        "Financial values extracted without a row label."
                    )

            # -------------------------------------------------
            # Resolve all source rows for provenance.
            # -------------------------------------------------

            source_rows_for_provenance = (
                reconstruction["source_rows"]
                if reconstruction
                else [row_index]
            )

            row_provenance = get_row_provenance(
                table,
                source_rows_for_provenance,
            )

            # Reuse the exact same cell records in both locations.
            raw_cells = row_provenance["raw_cells"]

            # -------------------------------------------------
            # Resolve labels and content.
            # -------------------------------------------------

            final_label = (
                normalized_label or label
            )

            if not final_label and values:

                metric = "Unlabelled financial row"

            else:

                metric = final_label

            # Capture parent context for this chunk.
            current_parent_label = parent_label

            content = build_chunk_content(
                table_title=table_title,
                section=section,
                parent_label=current_parent_label,
                metric=metric,
                values=values,
            )

            chunk_identifier = (
                f"table:{table_index}:row:{row_index}"
            )

            chunk = FinancialChunk(
                chunk_id=stable_chunk_id(
                    document_id,
                    chunk_identifier,
                ),

                document_id=document_id,

                chunk_type="financial_table_row",

                content=content,

                source=ChunkSource(
                    document_id=document_id,

                    source_type="financial_table_row",

                    page_numbers=get_table_pages(
                        table
                    ),

                    table_index=table_index,

                    # Primary source row for this chunk.
                    row_index=row_index,

                    provenance={
                        "table": get_table_provenance(
                            table
                        ),

                        "row": row_provenance,

                        "reconstructed_source_rows": (
                            source_rows_for_provenance
                        ),
                    },
                ),

                table_context=FinancialTableContext(
                    table_index=table_index,
                    table_label=table_title,
                    section=section,
                    parent_label=current_parent_label,
                    column_headers=[
                        headers[col]
                        for col in sorted(headers)
                    ],
                ),

                raw_label=label or None,

                normalized_label=normalized_label,

                label_continuation_candidates=(
                    find_adjacent_label_candidate(
                        rows,
                        row_index,
                    )
                    if not reconstruction
                    else []
                ),

                column_values=values,

                normalized_values={
                    value.column_header
                    or f"Column {value.column_index}": (
                        value.raw_value
                    )
                    for value in values
                },

                normalization=normalization,

                raw_cells=raw_cells,

                needs_review=needs_review,

                review_reasons=review_reasons,
            )

            chunks.append(chunk)

            # -------------------------------------------------
            # Parent heading scope:
            # Apply it to the next data row only.
            # -------------------------------------------------

            if current_parent_label is not None:
                parent_label = None

    return chunks


# =========================================================
# STANDALONE FINANCIAL TEXT
# =========================================================

def create_standalone_chunks(
    document: dict[str, Any],
) -> list[FinancialChunk]:
    """
    Convert standalone financial text into separate chunks.

    These records are not automatically merged into tables.
    Unverified relationships remain flagged for review.
    """

    document_id = document["document_id"]

    chunks = []

    for record in document.get(
        "continuation_records",
        [],
    ):

        original_text = clean_text(
            record.get("original_text")
            or record.get("text")
        )

        if not original_text:
            continue

        source_text_index = record.get(
            "source_text_index"
        )

        chunk = FinancialChunk(
            chunk_id=stable_chunk_id(
                document_id,
                f"standalone:{source_text_index}",
            ),

            document_id=document_id,

            chunk_type="standalone_financial_text",

            content=original_text,

            source=ChunkSource(
                document_id=document_id,

                source_type="standalone_financial_text",

                page_numbers=record.get(
                    "pages",
                    [],
                ),

                source_text_index=source_text_index,

                source_ref=record.get(
                    "self_ref"
                ),

                provenance={
                    "parent": record.get("parent"),

                    "content_layer": record.get(
                        "content_layer"
                    ),

                    "label": record.get("label"),

                    "bbox": record.get("bbox"),

                    "charspan": record.get("charspan"),

                    "continuation_of_table": record.get(
                        "continuation_of_table"
                    ),

                    "needs_verification": record.get(
                        "needs_verification",
                        True,
                    ),
                },
            ),

            needs_review=True,

            review_reasons=[
                "Standalone financial text has not been verified "
                "as a table continuation."
            ],
        )

        chunks.append(chunk)

    return chunks


# =========================================================
# DOCUMENT CHUNKING
# =========================================================

def chunk_document(
    document: dict[str, Any],
) -> ChunkedDocument:
    """Create a validated chunked-document model."""

    if document.get("schema_name") != (
        "FinSightNormalizedDocument"
    ):

        raise ValueError(
            "Input must be a FinSightNormalizedDocument."
        )

    document_id = document.get(
        "document_id"
    )

    if not document_id:
        raise ValueError(
            "Document ID is missing."
        )

    table_chunks = create_table_chunks(
        document
    )

    standalone_chunks = create_standalone_chunks(
        document
    )

    chunks = (
        table_chunks + standalone_chunks
    )

    return ChunkedDocument(
        document_id=document_id,

        source_schema_name=document["schema_name"],

        source_version=document.get(
            "source_version"
        ),

        chunk_count=len(chunks),

        chunks=chunks,
    )


# =========================================================
# DOCUMENT VALIDATION
# =========================================================

def validate_chunked_document(
    document: ChunkedDocument,
) -> None:
    """
    Validate structural integrity and reconstruction provenance.
    """

    if document.chunk_count != len(
        document.chunks
    ):

        raise ValueError(
            "Chunk count does not match actual chunks."
        )

    chunk_ids = [
        chunk.chunk_id
        for chunk in document.chunks
    ]

    if len(chunk_ids) != len(
        set(chunk_ids)
    ):

        raise ValueError(
            "Duplicate chunk IDs detected."
        )

    for chunk in document.chunks:

        if not chunk.content.strip():

            raise ValueError(
                f"Empty chunk detected: {chunk.chunk_id}"
            )

        if chunk.document_id != document.document_id:

            raise ValueError(
                "Chunk document ID mismatch."
            )

        if chunk.chunk_type == "financial_table_row":

            if chunk.source.table_index is None:

                raise ValueError(
                    "Table chunk missing table index."
                )

            if chunk.source.row_index is None:

                raise ValueError(
                    "Table chunk missing row index."
                )

        # -------------------------------------------------
        # Reconstruction-specific validation.
        # -------------------------------------------------

        if chunk.normalization.applied:

            source_rows = (
                chunk.normalization.source_rows
            )

            if not source_rows:

                raise ValueError(
                    "Normalized chunk missing source rows."
                )

            if not chunk.normalization.reason:

                raise ValueError(
                    "Normalized chunk missing explanation."
                )

            if not chunk.normalized_label:

                raise ValueError(
                    "Normalized chunk missing normalized label."
                )

            if not chunk.raw_cells:

                raise ValueError(
                    f"Normalized chunk has no raw cell provenance: "
                    f"{chunk.chunk_id}"
                )

            represented_rows = {
                cell.get("row")
                for cell in chunk.raw_cells
                if cell.get("row") is not None
            }

            missing_rows = (
                set(source_rows) - represented_rows
            )

            if missing_rows:

                raise ValueError(
                    f"Normalized chunk {chunk.chunk_id} "
                    f"is missing raw cell provenance for "
                    f"source rows: {sorted(missing_rows)}"
                )

            if not chunk.normalization.original_fragments:

                raise ValueError(
                    f"Normalized chunk {chunk.chunk_id} "
                    "has no original fragments recorded."
                )

            provenance_rows = set(
                chunk.source.provenance.get(
                    "row",
                    {},
                ).get(
                    "source_rows",
                    [],
                )
            )

            if provenance_rows != set(source_rows):

                raise ValueError(
                    f"Normalized chunk {chunk.chunk_id} "
                    "has inconsistent source-row provenance."
                )


# =========================================================
# CLI
# =========================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="FinSight financial-aware chunking."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to normalized document JSON.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path.",
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # Resolve input.
    # -----------------------------------------------------

    if args.input:

        input_path = args.input

    else:

        files = sorted(
            NORMALIZED_DIR.glob(
                "*_tables.json"
            )
        )

        if len(files) != 1:

            raise RuntimeError(
                "Expected exactly one normalized JSON file. "
                "Use --input to specify one."
            )

        input_path = files[0]

    # -----------------------------------------------------
    # Load and process.
    # -----------------------------------------------------

    document = load_json(
        input_path
    )

    chunked_document = chunk_document(
        document
    )

    validate_chunked_document(
        chunked_document
    )

    # -----------------------------------------------------
    # Save output.
    # -----------------------------------------------------

    output_path = args.output or (
        CHUNKED_DIR
        / f"{chunked_document.document_id}_chunks.json"
    )

    save_json_atomic(
        chunked_document.model_dump(
            mode="json"
        ),
        output_path,
    )

    # -----------------------------------------------------
    # Statistics.
    # -----------------------------------------------------

    table_count = sum(
        chunk.chunk_type == "financial_table_row"
        for chunk in chunked_document.chunks
    )

    standalone_count = sum(
        chunk.chunk_type == "standalone_financial_text"
        for chunk in chunked_document.chunks
    )

    review_count = sum(
        chunk.needs_review
        for chunk in chunked_document.chunks
    )

    normalized_count = sum(
        chunk.normalization.applied
        for chunk in chunked_document.chunks
    )

    # -----------------------------------------------------
    # Report.
    # -----------------------------------------------------

    print("=" * 65)
    print("FINSIGHT FINANCIAL CHUNKING")
    print("=" * 65)

    print(
        f"Document ID:       {chunked_document.document_id}"
    )

    print(
        f"Total chunks:      {chunked_document.chunk_count}"
    )

    print(
        f"Table row chunks:  {table_count}"
    )

    print(
        f"Standalone chunks: {standalone_count}"
    )

    print(
        f"Needs review:      {review_count}"
    )

    print(
        f"Normalized chunks: {normalized_count}"
    )

    print(
        f"Output:            {output_path}"
    )

    print("=" * 65)
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()
