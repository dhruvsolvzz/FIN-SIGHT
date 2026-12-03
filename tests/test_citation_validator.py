
import pytest

from app.schemas.answer import AnswerClaim, GeneratedAnswer
from app.services.context_builder import ContextBuilder
from app.services.citation_validator import CitationValidator


@pytest.fixture
def context():
    fake_results = [
        type(
            "FakeResult",
            (),
            {
                "chunk_id": "chunk-001",
                "score": 0.85,
                "content": "Total Assets: $27,275,300",
                "document_id": "document-001",
                "chunk_type": "financial_table",
                "page_numbers": [3],
                "table_index": 1,
                "row_index": 10,
                "table_label": "Balance Sheet",
                "section": "ASSETS",
                "parent_label": None,
                "needs_review": False,
                "payload": {},
            },
        )(),
        type(
            "FakeResult",
            (),
            {
                "chunk_id": "chunk-002",
                "score": 0.80,
                "content": "Total Liabilities: $24,664,500",
                "document_id": "document-001",
                "chunk_type": "financial_table",
                "page_numbers": [3],
                "table_index": 1,
                "row_index": 16,
                "table_label": "Balance Sheet",
                "section": "LIABILITIES",
                "parent_label": None,
                "needs_review": False,
                "payload": {},
            },
        )(),
    ]

    return ContextBuilder().build(
        "Compare assets and liabilities.",
        fake_results,
    )


@pytest.fixture
def validator():
    return CitationValidator()


def test_valid_citations(validator, context):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Assets were $27,275,300.",
                citations=["E1"],
            )
        ],
        insufficient_evidence=False,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is True
    assert result.valid_citations == ["E1"]
    assert result.errors == []


def test_unknown_citation(validator, context):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Assets were $27,275,300.",
                citations=["E99"],
            )
        ],
        insufficient_evidence=False,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is False
    assert result.unknown_citations == ["E99"]


def test_duplicate_citations(validator, context):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Assets were $27,275,300.",
                citations=["E1", "E1"],
            )
        ],
        insufficient_evidence=False,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is False
    assert result.duplicate_citations == ["E1"]


def test_missing_citations(validator, context):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Assets were $27,275,300.",
                citations=[],
            )
        ],
        insufficient_evidence=False,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is False
    assert any(
        "no supporting citations" in error
        for error in result.errors
    )


def test_insufficient_evidence_without_citations(
    validator,
    context,
):
    answer = GeneratedAnswer(
        claims=[],
        insufficient_evidence=True,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is True
    assert result.valid_citations == []
    assert result.errors == []


def test_insufficient_evidence_with_claims(
    validator,
    context,
):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Assets were $27,275,300.",
                citations=["E1"],
            )
        ],
        insufficient_evidence=True,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is False


def test_valid_multiple_citations(validator, context):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Assets were $27,275,300.",
                citations=["E1"],
            ),
            AnswerClaim(
                text="Liabilities were $24,664,500.",
                citations=["E2"],
            ),
        ],
        insufficient_evidence=False,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is True
    assert result.valid_citations == ["E1", "E2"]
    assert result.errors == []


def test_unknown_and_valid_citations(validator, context):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Financial information is available.",
                citations=["E1", "E99"],
            )
        ],
        insufficient_evidence=False,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is False
    assert result.valid_citations == ["E1"]
    assert result.unknown_citations == ["E99"]


def test_same_citation_can_support_multiple_claims(
    validator,
    context,
):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Assets were reported in the Balance Sheet.",
                citations=["E1"],
            ),
            AnswerClaim(
                text="The asset figure was $27,275,300.",
                citations=["E1"],
            ),
        ],
        insufficient_evidence=False,
    )

    result = validator.validate(answer, context)

    assert result.is_valid is True
    assert result.valid_citations == ["E1"]
    assert result.errors == []
