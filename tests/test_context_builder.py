
from dataclasses import replace

import pytest

from app.services.context_builder import ContextBuilder
from app.services.retrieval_service import RetrievalResult


@pytest.fixture
def retrieval_result():
    return RetrievalResult(
        chunk_id="chunk-001",
        score=0.85,
        content="Total Assets: $27,275,300",
        document_id="document-001",
        chunk_type="financial_table",
        page_numbers=[3],
        table_index=1,
        row_index=10,
        table_label="Balance Sheet",
        section="ASSETS",
        parent_label=None,
        needs_review=False,
        payload={},
    )


def test_builds_evidence_context(retrieval_result):
    builder = ContextBuilder()

    context = builder.build(
        question="What were total assets in 1997?",
        retrieval_results=[retrieval_result],
    )

    assert context.question == "What were total assets in 1997?"
    assert context.evidence_count == 1

    evidence = context.evidence[0]

    assert evidence.evidence_id == "E1"
    assert evidence.content == "Total Assets: $27,275,300"

    assert evidence.source.chunk_id == "chunk-001"
    assert evidence.source.document_id == "document-001"
    assert evidence.source.page_numbers == [3]
    assert evidence.source.table_label == "Balance Sheet"
    assert evidence.source.row_index == 10


def test_empty_question_raises_error(retrieval_result):
    builder = ContextBuilder()

    with pytest.raises(ValueError, match="Question cannot be empty"):
        builder.build("   ", [retrieval_result])


def test_empty_retrieval_results():
    builder = ContextBuilder()

    context = builder.build(
        question="What were total assets?",
        retrieval_results=[],
    )

    assert context.evidence_count == 0
    assert context.evidence == []


def test_preserves_review_status(retrieval_result):
    retrieval_result = replace(retrieval_result, needs_review=True)

    context = ContextBuilder().build(
        "What is this financial value?",
        [retrieval_result],
    )

    assert context.evidence[0].source.needs_review is True


def test_skips_empty_content(retrieval_result):
    retrieval_result = replace(retrieval_result, content="   ")

    context = ContextBuilder().build(
        "What were total assets?",
        [retrieval_result],
    )

    assert context.evidence_count == 0
