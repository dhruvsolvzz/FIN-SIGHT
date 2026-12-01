
import pytest

from app.services.financial_chunker import (
    chunk_document,
    validate_chunked_document,
)


DOCUMENT_ID = "25ad5689-6cd4-4fea-ba66-61f7596197ea"


def make_grid(rows: list[list[str]]) -> list[list[dict]]:
    """Build a normalized grid resembling FinSight's table output."""

    grid = []

    for row_index, row_values in enumerate(rows):
        grid_row = []

        for col_index, value in enumerate(row_values):
            text = value

            bbox = (
                {
                    "l": float(col_index * 100),
                    "t": float(row_index * 20),
                    "r": float(col_index * 100 + 80),
                    "b": float(row_index * 20 + 15),
                    "coord_origin": "TOPLEFT",
                }
                if text
                else None
            )

            raw_cell = {
                "row_span": 1,
                "col_span": 1,
                "start_row_offset_idx": row_index,
                "end_row_offset_idx": row_index + 1,
                "start_col_offset_idx": col_index,
                "end_col_offset_idx": col_index + 1,
                "text": text,
                "column_header": False,
                "row_header": col_index == 0 and bool(text),
                "row_section": False,
                "fillable": False,
                "bbox": bbox,
            }

            grid_row.append(
                {
                    "row": row_index,
                    "col": col_index,
                    "text": text,
                    "is_missing": False,
                    "is_anchor": True,
                    "covered_by": None,
                    "row_span": 1,
                    "col_span": 1,
                    "column_header": False,
                    "row_header": col_index == 0 and bool(text),
                    "row_section": False,
                    "fillable": False,
                    "bbox": bbox,
                    "raw_cell": raw_cell,
                }
            )

        grid.append(grid_row)

    return grid


def make_table(
    table_index: int,
    rows: list[list[str]],
    page: int,
) -> dict:
    return {
        "table_index": table_index,
        "label": f"Table {table_index}",
        "dimensions": {
            "rows": len(rows),
            "cols": len(rows[0]),
        },
        "pages": [page],
        "provenance": {},
        "grid": make_grid(rows),
        "anchor_cells": [],
        "raw_table_cells": [],
        "statistics": {},
        "missing_positions": [],
    }


@pytest.fixture
def normalized_document() -> dict:
    """A small normalized document containing the three verified cases."""

    cash_rows = [
        ["CASH, Beginning of Year", "$4,330,000"],
        ["RECEIPTS:", ""],
        ["Contributions", "$15,396,000"],
        ["Interest", "1,504,500"],
        ["Total Receipts", "16,900,500"],
        ["PAYMENTS:", ""],
        ["Claims", "8,370,700"],
        ["Insurance Premiums", "1,546,200"],
        ["Administrative Expenses", "925,000"],
        ["Dividends", "380,000"],
        ["Restricted Cash", "5,000"],
        ["Investments", "5,691,100"],
        ["Prepaid Expenses", "17,50"],
        ["", "0"],
        ["Purchase of Equipment", "-"],
        ["Debt Payments", "-"],
        ["Total Payment", "16,935,500"],
        ["Total Change in Cash", "(35,000)"],
        ["End of Year", "$4,295,000"],
        ["CASH,", ""],
    ]

    balance_rows = [
        ["", "1997", "1996"],
        ["ASSETS", "", ""],
        [":", "", ""],
        ["Cash and Cash Equivalents", "4,295,000", "4,330,000"],
        ["Restricted Cash", "12,000", "7,000"],
        ["Investments", "22,793,300", "17,102,200"],
        ["Receivables", "77,500", "117,500"],
        [
            "Fixed Assets (Net of Accumulated Depreciation)",
            "45,000",
            "55,000",
        ],
        ["Prepaid", "52,500", "70,000"],
        ["Expenses", "", ""],
        ["Total Assets", "27,275,300", "21,681,700"],
        ["LIABILITIES AND EQUITY", "", ""],
        ["LIABILITIES:", "", ""],
        [
            "Unpaid Losses and Loss Adjustment Expenses",
            "24,102,000",
            "19,281,400",
        ],
        ["Unallocated Loss Adjustment Expenses", "500,000", "437,500"],
        ["Accounts Payable", "62,500", "62,500"],
        ["Total Liabilities", "24,664,500", "19,781,400"],
        ["EQUITY:", "", ""],
        ["Retained", "2,610,800", "1,900,300"],
        ["Earnings", "", ""],
        [
            "Total Liabilities and Equity",
            "27,275,300",
            "21,681,700",
        ],
    ]

    return {
        "schema_name": "FinSightNormalizedDocument",
        "source_version": "1.12.0",
        "document_id": DOCUMENT_ID,
        "tables": [
            make_table(0, cash_rows, 2),
            make_table(1, balance_rows, 3),
        ],
        "continuation_records": [
            {
                "source_text_index": 100,
                "original_text": "RETAINED EARNINGS, End of Year",
                "pages": [4],
                "self_ref": "#/texts/100",
                "parent": None,
                "content_layer": "body",
                "needs_verification": True,
                "continuation_of_table": None,
            }
        ],
    }


def get_table_chunk(
    chunked_document,
    table_index: int,
    row_index: int,
):
    matches = [
        chunk
        for chunk in chunked_document.chunks
        if chunk.source.table_index == table_index
        and chunk.source.row_index == row_index
    ]

    assert len(matches) == 1

    return matches[0]


def test_cash_activity_prepaid_reconstruction(
    normalized_document,
):
    result = chunk_document(normalized_document)

    chunk = get_table_chunk(result, 0, 12)

    assert chunk.normalization.applied is True

    assert chunk.normalized_label == "Prepaid Expenses"

    assert "17,500" in chunk.content

    assert [
        value.raw_value
        for value in chunk.column_values
    ] == ["17,500"]

    assert chunk.normalization.source_rows == [12, 13]

    assert chunk.normalization.original_fragments == [
        "17,50",
        "0",
    ]

    assert chunk.needs_review is False


def test_balance_sheet_prepaid_reconstruction(
    normalized_document,
):
    result = chunk_document(normalized_document)

    chunk = get_table_chunk(result, 1, 8)

    assert chunk.raw_label == "Prepaid"

    assert chunk.normalized_label == "Prepaid Expenses"

    assert "1997: 52,500" in chunk.content
    assert "1996: 70,000" in chunk.content

    assert chunk.normalization.source_rows == [8, 9]

    assert chunk.normalization.original_fragments == [
        "Prepaid",
        "Expenses",
    ]


def test_balance_sheet_retained_earnings_reconstruction(
    normalized_document,
):
    result = chunk_document(normalized_document)

    chunk = get_table_chunk(result, 1, 18)

    assert chunk.raw_label == "Retained"

    assert chunk.normalized_label == "Retained Earnings"

    assert "1997: 2,610,800" in chunk.content
    assert "1996: 1,900,300" in chunk.content

    assert chunk.normalization.source_rows == [18, 19]

    assert chunk.normalization.original_fragments == [
        "Retained",
        "Earnings",
    ]


@pytest.mark.parametrize(
    "table_index,primary_row,continuation_row",
    [
        (0, 12, 13),
        (1, 8, 9),
        (1, 18, 19),
    ],
)
def test_reconstruction_preserves_all_source_rows(
    normalized_document,
    table_index,
    primary_row,
    continuation_row,
):
    result = chunk_document(normalized_document)

    chunk = get_table_chunk(
        result,
        table_index,
        primary_row,
    )

    represented_rows = {
        cell["row"]
        for cell in chunk.raw_cells
    }

    assert primary_row in represented_rows
    assert continuation_row in represented_rows

    assert (
        chunk.source.provenance["row"]["source_rows"]
        == [primary_row, continuation_row]
    )


def test_reconstruction_preserves_empty_cells(
    normalized_document,
):
    result = chunk_document(normalized_document)

    prepaid = get_table_chunk(result, 0, 12)

    empty_cells = [
        cell
        for cell in prepaid.raw_cells
        if cell["text"] == ""
    ]

    assert len(empty_cells) == 1

    assert empty_cells[0]["row"] == 13
    assert empty_cells[0]["col"] == 0


def test_continuation_rows_are_not_emitted_separately(
    normalized_document,
):
    result = chunk_document(normalized_document)

    table_rows = {
        (
            chunk.source.table_index,
            chunk.source.row_index,
        )
        for chunk in result.chunks
        if chunk.chunk_type == "financial_table_row"
    }

    assert (0, 13) not in table_rows
    assert (1, 9) not in table_rows
    assert (1, 19) not in table_rows


def test_standalone_financial_text_remains_separate(
    normalized_document,
):
    result = chunk_document(normalized_document)

    standalone = [
        chunk
        for chunk in result.chunks
        if chunk.chunk_type == "standalone_financial_text"
    ]

    assert len(standalone) == 1

    chunk = standalone[0]

    assert (
        chunk.content
        == "RETAINED EARNINGS, End of Year"
    )

    assert chunk.needs_review is True

    assert chunk.source.provenance[
        "continuation_of_table"
    ] is None


def test_chunk_ids_are_deterministic_and_unique(
    normalized_document,
):
    first = chunk_document(normalized_document)
    second = chunk_document(normalized_document)

    first_ids = [
        chunk.chunk_id
        for chunk in first.chunks
    ]

    second_ids = [
        chunk.chunk_id
        for chunk in second.chunks
    ]

    assert first_ids == second_ids

    assert len(first_ids) == len(set(first_ids))


def test_chunked_document_passes_validation(
    normalized_document,
):
    result = chunk_document(normalized_document)

    validate_chunked_document(result)

    assert result.chunk_count == len(result.chunks)


def test_cash_end_of_year_reconstruction(
    normalized_document,
):
    result = chunk_document(normalized_document)

    chunk = get_table_chunk(result, 0, 18)

    assert chunk.normalized_label == "CASH, End of Year"

    assert "CASH, End of Year" in chunk.content

    assert chunk.normalization.source_rows == [18, 19]

    assert chunk.normalization.original_fragments == [
        "End of Year",
        "CASH,",
    ]







def test_parent_heading_is_context_not_an_independent_chunk():
    rows = [
        ["", "LIABILITY", "COMPENSATION", "1997", "1996"],
        ["", "", "", "", ""],
        ["REVENUES:", "", "", "", ""],
        ["EXPENSES:", "", "", "", ""],
        ["Losses and Loss Adjustment Expenses", "", "", "", ""],
        ["Incurred", "100", "200", "300", "400"],
    ]

    document = {
        "schema_name": "FinSightNormalizedDocument",
        "source_version": "1.12.0",
        "document_id": DOCUMENT_ID,
        "tables": [
            make_table(2, rows, 4),
        ],
        "continuation_records": [],
    }

    result = chunk_document(document)

    table_chunks = [
        chunk for chunk in result.chunks
        if chunk.chunk_type == "financial_table_row"
    ]

    # The parent heading must not become an independent chunk.
    assert all(
        chunk.source.row_index != 4
        for chunk in table_chunks
    )

    incurred = next(
        chunk for chunk in table_chunks
        if chunk.source.row_index == 5
    )

    assert incurred.table_context.parent_label == (
        "Losses and Loss Adjustment Expenses"
    )

    assert "Parent: Losses and Loss Adjustment Expenses" in (
        incurred.content
    )
