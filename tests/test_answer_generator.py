
from unittest.mock import Mock

from app.schemas.answer import GeneratedAnswer
from app.services.answer_generator import AnswerGenerator
from app.services.context_builder import (
    ContextBuilder,
    EvidenceContext,
)


def test_generate_returns_structured_answer():

    expected = GeneratedAnswer(
        answer="Total assets in 1997 were $27,275,300.",
        citations=["E1"],
        insufficient_evidence=False,
    )

    mock_structured_llm = Mock()
    mock_structured_llm.invoke.return_value = expected

    generator = AnswerGenerator.__new__(AnswerGenerator)
    generator.structured_llm = mock_structured_llm

    context = EvidenceContext(
        question="What were total assets in 1997?",
        evidence=[],
    )

    # Supply evidence so the generator invokes the mocked LLM.
    context = ContextBuilder().build(
        "What were total assets in 1997?",
        [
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
            )()
        ],
    )

    result = generator.generate(context)

    assert result == expected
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

    assert result.insufficient_evidence is True
    assert result.citations == []
    mock_structured_llm.invoke.assert_not_called()
