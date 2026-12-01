
import json
from collections import Counter
from pathlib import Path

import pytest

from app.services.financial_chunker import (
    chunk_document,
    validate_chunked_document,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCUMENT_ID = "25ad5689-6cd4-4fea-ba66-61f7596197ea"

NORMALIZED_PATH = (
    PROJECT_ROOT
    / "data"
    / "normalized"
    / f"{DOCUMENT_ID}_tables.json"
)


# =========================================================
# ACTUAL DOCUMENT FIXTURE
# =========================================================

@pytest.fixture(scope="module")
def actual_chunked_document():
    """
    Load the actual normalized financial PDF and run
    the complete financial chunking pipeline.
    """

    if not NORMALIZED_PATH.exists():
        pytest.fail(
            f"Normalized document not found: {NORMALIZED_PATH}"
        )

    with NORMALIZED_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        normalized_document = json.load(file)

    assert normalized_document["document_id"] == DOCUMENT_ID

    result = chunk_document(normalized_document)

    validate_chunked_document(result)

    return result


# =========================================================
# TEST HELPERS
# =========================================================

def get_table_chunk(
    document,
    table_index: int,
    row_index: int,
):
    """Retrieve a specific table-row chunk."""

    matches = [
        chunk
        for chunk in document.chunks
        if (
            chunk.chunk_type == "financial_table_row"
            and chunk.source.table_index == table_index
            and chunk.source.row_index == row_index
        )
    ]

    assert len(matches) == 1, (
        f"Expected exactly one chunk for "
        f"table={table_index}, row={row_index}; "
        f"found {len(matches)}"
    )

    return matches[0]


def get_values_by_header(chunk) -> dict[str, str]:
    """
    Return column values mapped to their actual headers.

    Original financial strings remain unchanged.
    """

    return {
        (
            value.column_header
            or f"Column {value.column_index}"
        ): value.raw_value
        for value in chunk.column_values
    }


def get_table_headers(
    document,
    table_index: int,
) -> list[str]:
    """Get the column headers stored in table context."""

    matches = [
        chunk
        for chunk in document.chunks
        if (
            chunk.chunk_type == "financial_table_row"
            and chunk.source.table_index == table_index
        )
    ]

    assert matches

    return matches[0].table_context.column_headers


# =========================================================
# DOCUMENT-LEVEL INTEGRATION TESTS
# =========================================================

def test_actual_document_has_five_tables(
    actual_chunked_document,
):
    table_indices = {
        chunk.source.table_index
        for chunk in actual_chunked_document.chunks
        if chunk.chunk_type == "financial_table_row"
    }

    assert table_indices == {0, 1, 2, 3, 4}


def test_actual_document_chunk_counts(
    actual_chunked_document,
):
    chunks = actual_chunked_document.chunks

    table_chunks = [
        chunk for chunk in chunks
        if chunk.chunk_type == "financial_table_row"
    ]

    standalone_chunks = [
        chunk for chunk in chunks
        if chunk.chunk_type == "standalone_financial_text"
    ]

    counts = Counter(
        chunk.source.table_index
        for chunk in table_chunks
    )

    assert len(chunks) == 74
    assert len(table_chunks) == 67
    assert len(standalone_chunks) == 7

    assert counts == {
        0: 15,
        1: 13,
        2: 13,
        3: 13,
        4: 13,
    }


def test_actual_document_has_four_verified_reconstructions(
    actual_chunked_document,
):
    normalized = [
        chunk
        for chunk in actual_chunked_document.chunks
        if chunk.normalization.applied
    ]

    assert len(normalized) == 4

    assert all(
        chunk.raw_cells
        for chunk in normalized
    )

    assert all(
        chunk.normalization.original_fragments
        for chunk in normalized
    )


def test_actual_document_review_count(
    actual_chunked_document,
):
    review_chunks = [
        chunk
        for chunk in actual_chunked_document.chunks
        if chunk.needs_review
    ]

    assert len(review_chunks) == 7

    assert all(
        chunk.chunk_type == "standalone_financial_text"
        for chunk in review_chunks
    )


# =========================================================
# TABLE 0: STATEMENT OF CASH ACTIVITY
# =========================================================

def test_cash_activity_financial_values(
    actual_chunked_document,
):
    # Total receipts
    receipts = get_table_chunk(
        actual_chunked_document,
        0,
        4,
    )

    assert "Total Receipts" in receipts.content

    assert get_values_by_header(receipts) == {
        "Column 1": "16,900,500",
    }

    # Total payments
    payments = get_table_chunk(
        actual_chunked_document,
        0,
        16,
    )

    assert get_values_by_header(payments) == {
        "Column 1": "16,935,500",
    }

    # Change in cash
    cash_change = get_table_chunk(
        actual_chunked_document,
        0,
        17,
    )

    assert "(35,000)" in cash_change.content


def test_cash_activity_reconstructed_prepaid_expenses(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        0,
        12,
    )

    assert chunk.normalized_label == "Prepaid Expenses"

    assert "17,500" in chunk.content

    assert chunk.normalization.source_rows == [12, 13]

    assert chunk.raw_cells


def test_cash_activity_reconstructed_end_of_year(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        0,
        18,
    )

    assert chunk.normalized_label == "CASH, End of Year"

    assert "$4,295,000" in chunk.content

    assert chunk.normalization.source_rows == [18, 19]


# =========================================================
# TABLE 1: BALANCE SHEET
# =========================================================

def test_balance_sheet_assets(
    actual_chunked_document,
):
    total_assets = get_table_chunk(
        actual_chunked_document,
        1,
        10,
    )

    assert get_values_by_header(total_assets) == {
        "1997": "$27,275,300",
        "1996": "$21,681,700",
    }


def test_balance_sheet_liabilities(
    actual_chunked_document,
):
    total_liabilities = get_table_chunk(
        actual_chunked_document,
        1,
        16,
    )

    assert get_values_by_header(total_liabilities) == {
        "1997": "24,664,500",
        "1996": "19,781,400",
    }


def test_balance_sheet_retained_earnings(
    actual_chunked_document,
):
    retained = get_table_chunk(
        actual_chunked_document,
        1,
        18,
    )

    assert retained.normalized_label == "Retained Earnings"

    assert get_values_by_header(retained) == {
        "1997": "2,610,800",
        "1996": "1,900,300",
    }


def test_balance_sheet_total_equity_and_liabilities(
    actual_chunked_document,
):
    total = get_table_chunk(
        actual_chunked_document,
        1,
        20,
    )

    assert get_values_by_header(total) == {
        "1997": "$27,275,300",
        "1996": "$21,681,700",
    }


# =========================================================
# TABLE 2: INCOME AND CHANGES IN RETAINED EARNINGS
# =========================================================

def test_income_statement_contributions(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        2,
        3,
    )

    assert get_values_by_header(chunk) == {
        "LIABILITY": "$5,356,000",
        "COMPENSATION": "$10,030,000",
        "1997": "$15,386,000",
        "1996": "$14,865,000",
    }


def test_income_statement_total_revenues(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        2,
        5,
    )

    assert get_values_by_header(chunk) == {
        "LIABILITY": "5,875,600",
        "COMPENSATION": "10,984,900",
        "1997": "16,860,500",
        "1996": "16,342,900",
    }


def test_income_statement_incurred_values(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        2,
        8,
    )

    assert chunk.table_context.parent_label == (
        "Losses and Loss Adjustment Expenses"
    )

    assert get_values_by_header(chunk) == {
        "LIABILITY": "4,020,000",
        "COMPENSATION": "9,238,800",
        "1997": "13,258,800",
        "1996": "13,015,600",
    }


def test_income_statement_net_income(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        2,
        16,
    )

    assert get_values_by_header(chunk) == {
        "LIABILITY": "77,600",
        "COMPENSATION": "632,900",
        "1997": "710,500",
        "1996": "615,100",
    }


# =========================================================
# TABLE 3: LIABILITY PROGRAM
# =========================================================

def test_liability_program_header_alignment(
    actual_chunked_document,
):
    headers = get_table_headers(
        actual_chunked_document,
        3,
    )

    assert headers == [
        "CLAIM YEAR / 1988-1992",
        "CLAIM YEAR / 1993",
        "CLAIM YEAR / 1994",
        "CLAIM YEAR / 1995",
        "CLAIM YEAR / 1996",
        "CLAIM YEAR / 1997",
        "CLAIM YEAR / TOTAL",
        "PRIOR YEAR / TOTALS",
    ]


def test_liability_program_incurred_values(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        3,
        8,
    )

    assert chunk.table_context.parent_label == (
        "Loss and Loss Adjustment Expenses"
    )

    assert get_values_by_header(chunk) == {
        "CLAIM YEAR / 1994": "42,000",
        "CLAIM YEAR / 1995": "60,000",
        "CLAIM YEAR / 1996": "240,000",
        "CLAIM YEAR / 1997": "3,678,000",
        "CLAIM YEAR / TOTAL": "4,020,000",
        "PRIOR YEAR / TOTALS": "3,798,300",
    }


def test_liability_program_net_income(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        3,
        16,
    )

    assert get_values_by_header(chunk) == {
        "CLAIM YEAR / 1988-1992": "(9,000)",
        "CLAIM YEAR / 1993": "79,100",
        "CLAIM YEAR / 1994": "5,100",
        "CLAIM YEAR / 1995": "5,400",
        "CLAIM YEAR / 1996": "(139,400)",
        "CLAIM YEAR / 1997": "136,400",
        "CLAIM YEAR / TOTAL": "77,600",
        "PRIOR YEAR / TOTALS": "100,500",
    }


# =========================================================
# TABLE 4: WORKERS' COMPENSATION PROGRAM
# =========================================================

def test_workers_compensation_header_alignment(
    actual_chunked_document,
):
    headers = get_table_headers(
        actual_chunked_document,
        4,
    )

    assert headers == [
        "CLAIM YEAR / 1988-1992",
        "CLAIM YEAR / 1993",
        "CLAIM YEAR / 1994",
        "CLAIM YEAR / 1995",
        "CLAIM YEAR / 1996",
        "CLAIM YEAR / 1997",
        "TOTAL",
        "PRIOR YEAR / TOTALS",
    ]


def test_workers_compensation_incurred_values(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        4,
        8,
    )

    assert chunk.table_context.parent_label == (
        "Loss and Loss Adjustment Expenses"
    )

    assert get_values_by_header(chunk) == {
        "CLAIM YEAR / 1988-1992": "(163,300)",
        "CLAIM YEAR / 1993": "79,000",
        "CLAIM YEAR / 1994": "(399,000)",
        "CLAIM YEAR / 1995": "128,500",
        "CLAIM YEAR / 1996": "543,000",
        "CLAIM YEAR / 1997": "9,050,600",
        "TOTAL": "9,238,800",
        "PRIOR YEAR / TOTALS": "9,217,300",
    }


def test_workers_compensation_net_income(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        4,
        16,
    )

    assert get_values_by_header(chunk) == {
        "CLAIM YEAR / 1988-1992": "(10,400)",
        "CLAIM YEAR / 1993": "23,800",
        "CLAIM YEAR / 1994": "582,800",
        "CLAIM YEAR / 1995": "(43,800)",
        "CLAIM YEAR / 1996": "(534,900)",
        "CLAIM YEAR / 1997": "615,400",
        "TOTAL": "632,900",
        "PRIOR YEAR / TOTALS": "514,600",
    }


# =========================================================
# ACCOUNTING HIERARCHY AND DATA INTEGRITY
# =========================================================

@pytest.mark.parametrize(
    "table_index, expected_parent",
    [
        (2, "Losses and Loss Adjustment Expenses"),
        (3, "Loss and Loss Adjustment Expenses"),
        (4, "Loss and Loss Adjustment Expenses"),
    ],
)
def test_incurred_parent_context_is_preserved(
    actual_chunked_document,
    table_index,
    expected_parent,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        table_index,
        8,
    )

    assert chunk.table_context.parent_label == expected_parent

    assert f"Parent: {expected_parent}" in chunk.content


def test_parent_context_does_not_leak_into_next_metric(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        2,
        9,
    )

    assert chunk.table_context.parent_label is None

    assert "Parent:" not in chunk.content


def test_reconstructed_source_rows_are_preserved(
    actual_chunked_document,
):
    normalized = [
        chunk
        for chunk in actual_chunked_document.chunks
        if chunk.normalization.applied
    ]

    assert len(normalized) == 4

    for chunk in normalized:

        expected_rows = set(
            chunk.normalization.source_rows
        )

        actual_rows = {
            cell["row"]
            for cell in chunk.raw_cells
        }

        assert expected_rows.issubset(actual_rows)


def test_negative_financial_values_preserve_parentheses(
    actual_chunked_document,
):
    chunk = get_table_chunk(
        actual_chunked_document,
        4,
        8,
    )

    values = get_values_by_header(chunk)

    assert values["CLAIM YEAR / 1988-1992"] == "(163,300)"
    assert values["CLAIM YEAR / 1994"] == "(399,000)"


def test_standalone_financial_text_is_not_merged(
    actual_chunked_document,
):
    standalone = [
        chunk
        for chunk in actual_chunked_document.chunks
        if chunk.chunk_type == "standalone_financial_text"
    ]

    assert len(standalone) == 7

    assert all(
        chunk.needs_review
        for chunk in standalone
    )

    assert all(
        chunk.table_context is None
        for chunk in standalone
    )
