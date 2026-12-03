
from unittest.mock import Mock

from app.schemas.answer import GeneratedAnswer, AnswerClaim
from app.services.answer_generator import AnswerGenerator
from app.services.context_builder import (
    EvidenceContext,
    EvidenceItem,
    EvidenceSource,
)


def create_test_evidence() -> EvidenceItem:
    """Create valid financial evidence for generator tests."""

    source = EvidenceSource(
        document_id="test-document",
        chunk_id="test-chunk",
        page_numbers=[3],
        table_label="Balance Sheet",
        table_index=1,
        row_index=10,
        section="ASSETS",
        parent_label=None,
        retrieval_score=0.95,
        needs_review=False,
        chunk_type="table_row",
    )

    return EvidenceItem(
        evidence_id="E1",
        content="Total assets: $27,275,300",
        source=source,
    )


def test_generate_returns_structured_answer():

    expected = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Total assets in 1997 were $27,275,300.",
                citations=["E1"],
            )
        ],
        insufficient_evidence=False,
    )

    mock_structured_llm = Mock()
    mock_structured_llm.invoke.return_value = expected

    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator.structured_llm = mock_structured_llm

    context = EvidenceContext(
        question="What were total assets in 1997?",
        evidence=[create_test_evidence()],
    )

    result = generator.generate(context)

    # Validate returned structured output.
    assert result == expected

    assert len(result.claims) == 1

    assert result.claims[0].text == (
        "Total assets in 1997 were $27,275,300."
    )

    assert result.claims[0].citations == ["E1"]

    assert result.insufficient_evidence is False

    # Ensure the LLM was called exactly once.
    mock_structured_llm.invoke.assert_called_once()


def test_empty_evidence_does_not_call_llm():

    mock_structured_llm = Mock()

    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator.structured_llm = mock_structured_llm

    context = EvidenceContext(
        question="What were total assets?",
        evidence=[],
    )

    result = generator.generate(context)

    assert result.claims == []

    assert result.insufficient_evidence is True

    # No evidence means no LLM call.
    mock_structured_llm.invoke.assert_not_called()
