
import json

from pathlib import Path

import pytest

from app.services.table_normalizer import (
    classify_financial_text,
    normalize_grid_cell,
    normalize_document_tables,
    validate_normalized_document,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_JSON = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "25ad5689-6cd4-4fea-ba66-61f7596197ea.json"
)


# ---------------------------------------------------------------------
# Classification tests
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "RETAINED EARNINGS, End of Year",
            "continuation_candidate",
        ),
        (
            "RETAINED EARNINGS, End of Year $175,000 $92,100",
            "continuation_candidate",
        ),
        (
            "$2,610,800",
            "standalone_financial_value",
        ),
        (
            "$1,900,300",
            "standalone_financial_value",
        ),
        (
            "$(16,900)",
            "standalone_financial_value",
        ),
        (
            "ANY JPA STATEMENT OF INCOME AND CHANGES IN RETAINED EARNINGS",
            None,
        ),
        (
            "ANY JPA COMBINING STATEMENT OF INCOME",
            None,
        ),
        (
            "Some unrelated text",
            None,
        ),
        (
            "",
            None,
        ),
    ],
)
def test_classify_financial_text(text, expected):
    assert classify_financial_text(text) == expected


# ---------------------------------------------------------------------
# Grid cell tests
# ---------------------------------------------------------------------

def test_normalize_missing_grid_cell():

    result = normalize_grid_cell(
        cell=None,
        row_index=0,
        col_index=1,
    )

    assert result["is_missing"] is True
    assert result["text"] == ""
    assert result["covered_by"] is None


def test_normalize_regular_anchor_cell():

    source_cell = {
        "text": "Total Liabilities",
        "start_row_offset_idx": 2,
        "start_col_offset_idx": 1,
        "end_row_offset_idx": 3,
        "end_col_offset_idx": 2,
        "row_span": 1,
        "col_span": 1,
    }

    result = normalize_grid_cell(
        cell=source_cell,
        row_index=2,
        col_index=1,
    )

    assert result["text"] == "Total Liabilities"
    assert result["is_anchor"] is True
    assert result["covered_by"] is None


def test_normalize_merged_cell_anchor():

    source_cell = {
        "text": "WORKERS' TOTALS",
        "start_row_offset_idx": 0,
        "start_col_offset_idx": 1,
        "end_row_offset_idx": 1,
        "end_col_offset_idx": 5,
        "row_span": 1,
        "col_span": 4,
    }

    result = normalize_grid_cell(
        cell=source_cell,
        row_index=0,
        col_index=1,
    )

    assert result["is_anchor"] is True
    assert result["col_span"] == 4
    assert result["text"] == "WORKERS' TOTALS"


def test_normalize_merged_cell_covered_position():

    source_cell = {
        "text": "WORKERS' TOTALS",
        "start_row_offset_idx": 0,
        "start_col_offset_idx": 1,
        "end_row_offset_idx": 1,
        "end_col_offset_idx": 5,
        "row_span": 1,
        "col_span": 4,
    }

    result = normalize_grid_cell(
        cell=source_cell,
        row_index=0,
        col_index=2,
    )

    assert result["is_anchor"] is False

    assert result["covered_by"] == {
        "row": 0,
        "col": 1,
    }


# ---------------------------------------------------------------------
# Document validation tests
# ---------------------------------------------------------------------

def test_normalized_document_has_valid_structure():

    source_document = {
        "schema_name": "DoclingDocument",
        "version": "1.12.0",
        "name": "test-document",

        "tables": [
            {
                "label": "table",
                "prov": [
                    {
                        "page_no": 1,
                        "bbox": None,
                    }
                ],
                "data": {
                    "num_rows": 2,
                    "num_cols": 2,
                    "grid": [
                        [
                            {
                                "text": "Revenue",
                                "start_row_offset_idx": 0,
                                "start_col_offset_idx": 0,
                                "end_row_offset_idx": 1,
                                "end_col_offset_idx": 1,
                                "row_span": 1,
                                "col_span": 1,
                            },
                            {
                                "text": "1000",
                                "start_row_offset_idx": 0,
                                "start_col_offset_idx": 1,
                                "end_row_offset_idx": 1,
                                "end_col_offset_idx": 2,
                                "row_span": 1,
                                "col_span": 1,
                            },
                        ],
                        [
                            {
                                "text": "Expenses",
                                "start_row_offset_idx": 1,
                                "start_col_offset_idx": 0,
                                "end_row_offset_idx": 2,
                                "end_col_offset_idx": 1,
                                "row_span": 1,
                                "col_span": 1,
                            },
                            {
                                "text": "500",
                                "start_row_offset_idx": 1,
                                "start_col_offset_idx": 1,
                                "end_row_offset_idx": 2,
                                "end_col_offset_idx": 2,
                                "row_span": 1,
                                "col_span": 1,
                            },
                        ],
                    ],
                    "table_cells": [],
                },
            }
        ],

        "texts": [
            {
                "self_ref": "#/texts/0",
                "label": "text",
                "content_layer": "body",
                "text": "$2,610,800",
                "orig": "$2,610,800",
                "prov": [
                    {
                        "page_no": 2,
                        "bbox": None,
                        "charspan": [0, 10],
                    }
                ],
            }
        ],
    }

    normalized = normalize_document_tables(
        source_document
    )

    validate_normalized_document(normalized)

    assert normalized["document_id"] == "test-document"
    assert normalized["table_count"] == 1

    assert normalized["tables"][0]["dimensions"] == {
        "rows": 2,
        "cols": 2,
    }

    assert normalized["tables"][0]["statistics"][
        "missing_grid_positions"
    ] == 0

    assert normalized["continuation_record_count"] == 1


# ---------------------------------------------------------------------
# Real financial document integration test
# ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_normalized_document():

    if not SOURCE_JSON.exists():
        pytest.skip(
            "Original FinSight processed PDF JSON is unavailable."
        )

    with SOURCE_JSON.open(
        "r",
        encoding="utf-8",
    ) as file:

        source_document = json.load(file)

    normalized = normalize_document_tables(
        source_document
    )

    validate_normalized_document(normalized)

    return normalized


def test_real_document_contains_five_tables(
    real_normalized_document,
):

    assert real_normalized_document["table_count"] == 5


def test_real_document_table_dimensions(
    real_normalized_document,
):

    expected_dimensions = [
        (20, 2),
        (21, 3),
        (18, 5),
        (18, 9),
        (18, 9),
    ]

    actual_dimensions = [
        (
            table["dimensions"]["rows"],
            table["dimensions"]["cols"],
        )
        for table in real_normalized_document["tables"]
    ]

    assert actual_dimensions == expected_dimensions


def test_real_document_has_no_missing_grid_positions(
    real_normalized_document,
):

    for table in real_normalized_document["tables"]:

        assert (
            table["statistics"]["missing_grid_positions"]
            == 0
        )


def test_real_document_has_expected_merged_cells(
    real_normalized_document,
):

    merged_cell_counts = [
        table["statistics"]["merged_cells"]
        for table in real_normalized_document["tables"]
    ]

    assert merged_cell_counts == [
        0,
        0,
        1,
        1,
        1,
    ]


def test_real_document_has_seven_financial_text_records(
    real_normalized_document,
):

    records = real_normalized_document[
        "continuation_records"
    ]

    assert len(records) == 7


def test_real_document_preserves_financial_values(
    real_normalized_document,
):

    records = real_normalized_document[
        "continuation_records"
    ]

    actual_values = {
        record["text"]
        for record in records
    }

    expected_values = {
        "RETAINED EARNINGS, End of Year",
        "$422,800",
        "$2,188,000",
        "$2,610,800",
        "$1,900,300",
        (
            "RETAINED EARNINGS, End of Year "
            "$175,000 $92,100 $(16,900) $23,400 "
            "$12,800 $136,400 $422,800 $345,200"
        ),
        (
            "RETAINED EARNINGS, End of Year "
            "$352,100 $262,000 $459,500 $280,000 "
            "$219,000 $615,400 $2,188,000 $1,555,100"
        ),
    }

    assert actual_values == expected_values


def test_financial_text_provenance_is_preserved(
    real_normalized_document,
):

    records = real_normalized_document[
        "continuation_records"
    ]

    for record in records:

        assert record["provenance"]
        assert record["pages"]

        assert record["needs_verification"] is True
        assert record["continuation_of_table"] is None

        for provenance in record["provenance"]:

            assert provenance["page_no"] is not None


def test_report_titles_are_not_in_financial_records(
    real_normalized_document,
):

    records = real_normalized_document[
        "continuation_records"
    ]

    for record in records:

        assert not record["text"].upper().startswith(
            "ANY JPA"
        )
