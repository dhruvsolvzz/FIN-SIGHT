
from unittest.mock import Mock

import pytest

from app.schemas.answer import AnswerClaim, GeneratedAnswer
from app.schemas.rag import RAGResponse
from app.schemas.faithfulness import (
    ClaimVerification,
    FaithfulnessReport,
)
from app.services.rag_service import RAGService
from app.services.context_builder import (
    EvidenceContext,
    EvidenceItem,
    EvidenceSource,
)
from app.services.citation_validator import CitationValidationResult


def make_faithfulness_report(
    claim_count: int,
    verdict: str = "supported",
) -> FaithfulnessReport:
    return FaithfulnessReport(
        verifications=[
            ClaimVerification(
                claim_index=index,
                verdict=verdict,
                explanation=f"Test verification: {verdict}.",
            )
            for index in range(claim_count)
        ]
    )


@pytest.fixture
def mock_dependencies():
    return {
        "retrieval_service": Mock(),
        "context_builder": Mock(),
        "answer_generator": Mock(),
        "citation_validator": Mock(),
        "faithfulness_verifier": Mock(),
    }


@pytest.fixture
def rag_service(mock_dependencies):
    return RAGService(
        retrieval_service=mock_dependencies["retrieval_service"],
        context_builder=mock_dependencies["context_builder"],
        answer_generator=mock_dependencies["answer_generator"],
        citation_validator=mock_dependencies["citation_validator"],
        faithfulness_verifier=mock_dependencies["faithfulness_verifier"],
    )


@pytest.fixture
def sample_context():
    evidence = EvidenceItem(
        evidence_id="E1",
        content="Total assets in 1997 were $27,275,300.",
        source=EvidenceSource(
            chunk_id="chunk-001",
            document_id="document-001",
            chunk_type="financial_table",
            retrieval_score=0.85,
        ),
    )

    return EvidenceContext(
        question="What were total assets in 1997?",
        evidence=[evidence],
    )


@pytest.fixture
def sample_answer():
    return GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Total assets in 1997 were $27,275,300.",
                citations=["E1"],
            )
        ],
        insufficient_evidence=False,
    )


@pytest.fixture
def valid_citation_result():
    return CitationValidationResult(
        is_valid=True,
        errors=[],
        valid_citations=["E1"],
        unknown_citations=[],
        duplicate_citations=[],
    )


def test_successful_rag_pipeline(
    rag_service,
    mock_dependencies,
    sample_context,
    sample_answer,
    valid_citation_result,
):
    retrieval = mock_dependencies["retrieval_service"]
    builder = mock_dependencies["context_builder"]
    generator = mock_dependencies["answer_generator"]
    validator = mock_dependencies["citation_validator"]
    verifier = mock_dependencies["faithfulness_verifier"]

    retrieval.search.return_value = [Mock()]
    builder.build.return_value = sample_context
    generator.generate.return_value = sample_answer
    validator.validate.return_value = valid_citation_result
    verifier.verify.return_value = make_faithfulness_report(1)

    response = rag_service.ask(
        question="What were total assets in 1997?"
    )

    assert isinstance(response, RAGResponse)
    assert response.answer == (
        "Total assets in 1997 were $27,275,300. 【E1】"
    )
    assert response.citations == ["E1"]
    assert response.citation_valid is True
    assert response.insufficient_evidence is False
    assert response.retrieval_count == 1
    assert response.faithfulness_verified is True
    assert len(response.faithfulness_verifications) == 1
    assert response.faithfulness_errors == []

    retrieval.search.assert_called_once()
    builder.build.assert_called_once()
    generator.generate.assert_called_once_with(sample_context)
    validator.validate.assert_called_once()
    verifier.verify.assert_called_once_with(
        answer=sample_answer,
        context=sample_context,
    )


def test_multiple_claims_are_formatted_individually(
    rag_service,
    mock_dependencies,
    sample_context,
):
    generated_answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Total assets were $27,275,300.",
                citations=["E1"],
            ),
            AnswerClaim(
                text="Total liabilities were $24,664,500.",
                citations=["E2"],
            ),
        ],
        insufficient_evidence=False,
    )

    mock_dependencies["retrieval_service"].search.return_value = [Mock()]
    mock_dependencies["context_builder"].build.return_value = sample_context
    mock_dependencies["answer_generator"].generate.return_value = generated_answer

    mock_dependencies["citation_validator"].validate.return_value = (
        CitationValidationResult(
            is_valid=True,
            errors=[],
            valid_citations=["E1", "E2"],
            unknown_citations=[],
            duplicate_citations=[],
        )
    )

    mock_dependencies["faithfulness_verifier"].verify.return_value = (
        make_faithfulness_report(2)
    )

    response = rag_service.ask("Compare assets and liabilities.")

    assert response.answer == (
        "Total assets were $27,275,300. 【E1】\n\n"
        "Total liabilities were $24,664,500. 【E2】"
    )
    assert response.citations == ["E1", "E2"]
    assert response.citation_valid is True
    assert response.faithfulness_verified is True
    assert len(response.faithfulness_verifications) == 2


def test_empty_question_rejected(rag_service, mock_dependencies):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.ask("   ")

    mock_dependencies["retrieval_service"].search.assert_not_called()


def test_invalid_top_k_rejected(rag_service, mock_dependencies):
    with pytest.raises(ValueError, match="top_k"):
        rag_service.ask(
            question="What were total assets?",
            top_k=0,
        )

    mock_dependencies["retrieval_service"].search.assert_not_called()


def test_no_retrieved_evidence(
    rag_service,
    mock_dependencies,
):
    retrieval = mock_dependencies["retrieval_service"]
    builder = mock_dependencies["context_builder"]
    generator = mock_dependencies["answer_generator"]
    validator = mock_dependencies["citation_validator"]
    verifier = mock_dependencies["faithfulness_verifier"]

    empty_context = EvidenceContext(
        question="What were total assets in 1997?",
        evidence=[],
    )

    insufficient_answer = GeneratedAnswer(
        claims=[],
        insufficient_evidence=True,
    )

    retrieval.search.return_value = []
    builder.build.return_value = empty_context
    generator.generate.return_value = insufficient_answer

    validator.validate.return_value = CitationValidationResult(
        is_valid=True,
        errors=[],
        valid_citations=[],
        unknown_citations=[],
        duplicate_citations=[],
    )

    response = rag_service.ask(
        "What were total assets in 1997?"
    )

    assert response.insufficient_evidence is True
    assert response.citations == []
    assert response.citation_valid is True
    assert response.retrieval_count == 0
    assert response.faithfulness_verified is None
    assert "sufficient evidence" in response.answer

    generator.generate.assert_called_once_with(empty_context)
    verifier.verify.assert_not_called()


def test_invalid_citations_fail_closed(
    rag_service,
    mock_dependencies,
    sample_context,
    sample_answer,
):
    retrieval = mock_dependencies["retrieval_service"]
    builder = mock_dependencies["context_builder"]
    generator = mock_dependencies["answer_generator"]
    validator = mock_dependencies["citation_validator"]
    verifier = mock_dependencies["faithfulness_verifier"]

    retrieval.search.return_value = [Mock()]
    builder.build.return_value = sample_context
    generator.generate.return_value = sample_answer

    validator.validate.return_value = CitationValidationResult(
        is_valid=False,
        errors=["Unknown citation: E99"],
        valid_citations=[],
        unknown_citations=["E99"],
        duplicate_citations=[],
    )

    response = rag_service.ask(
        "What were total assets in 1997?"
    )

    assert response.citation_valid is False
    assert response.citations == []
    assert response.insufficient_evidence is True
    assert "couldn't verify" in response.answer
    assert response.citation_errors == ["Unknown citation: E99"]
    assert response.faithfulness_verified is None

    verifier.verify.assert_not_called()


def test_metadata_filters_are_forwarded(
    rag_service,
    mock_dependencies,
    sample_context,
    sample_answer,
    valid_citation_result,
):
    retrieval = mock_dependencies["retrieval_service"]

    retrieval.search.return_value = []
    mock_dependencies["context_builder"].build.return_value = sample_context
    mock_dependencies["answer_generator"].generate.return_value = sample_answer
    mock_dependencies["citation_validator"].validate.return_value = (
        valid_citation_result
    )
    mock_dependencies["faithfulness_verifier"].verify.return_value = (
        make_faithfulness_report(1)
    )

    rag_service.ask(
        question="What were total assets?",
        top_k=10,
        document_id="document-123",
        table_index=1,
        section="ASSETS",
        page_number=3,
        chunk_type="table_row",
        include_review=True,
    )

    retrieval.search.assert_called_once_with(
        query="What were total assets?",
        top_k=10,
        document_id="document-123",
        table_index=1,
        section="ASSETS",
        page_number=3,
        chunk_type="table_row",
        include_review=True,
    )


def test_unsupported_claim_fails_closed(
    rag_service,
    mock_dependencies,
    sample_context,
    sample_answer,
    valid_citation_result,
):
    mock_dependencies["retrieval_service"].search.return_value = [Mock()]
    mock_dependencies["context_builder"].build.return_value = sample_context
    mock_dependencies["answer_generator"].generate.return_value = sample_answer
    mock_dependencies["citation_validator"].validate.return_value = (
        valid_citation_result
    )

    mock_dependencies["faithfulness_verifier"].verify.return_value = (
        make_faithfulness_report(1, verdict="unsupported")
    )

    response = rag_service.ask("What were total assets?")

    assert response.insufficient_evidence is True
    assert response.faithfulness_verified is False
    assert response.citations == []
    assert "could not verify" in response.answer
    assert len(response.faithfulness_errors) == 1
    assert "unsupported" in response.faithfulness_errors[0]


def test_uncertain_claim_fails_closed(
    rag_service,
    mock_dependencies,
    sample_context,
    sample_answer,
    valid_citation_result,
):
    mock_dependencies["retrieval_service"].search.return_value = [Mock()]
    mock_dependencies["context_builder"].build.return_value = sample_context
    mock_dependencies["answer_generator"].generate.return_value = sample_answer
    mock_dependencies["citation_validator"].validate.return_value = (
        valid_citation_result
    )

    mock_dependencies["faithfulness_verifier"].verify.return_value = (
        make_faithfulness_report(1, verdict="uncertain")
    )

    response = rag_service.ask("What were total assets?")

    assert response.insufficient_evidence is True
    assert response.faithfulness_verified is False
    assert response.citations == []
    assert "uncertain" in response.faithfulness_errors[0]


def test_verifier_exception_fails_closed(
    rag_service,
    mock_dependencies,
    sample_context,
    sample_answer,
    valid_citation_result,
):
    mock_dependencies["retrieval_service"].search.return_value = [Mock()]
    mock_dependencies["context_builder"].build.return_value = sample_context
    mock_dependencies["answer_generator"].generate.return_value = sample_answer
    mock_dependencies["citation_validator"].validate.return_value = (
        valid_citation_result
    )

    mock_dependencies["faithfulness_verifier"].verify.side_effect = (
        RuntimeError("LLM provider unavailable")
    )

    response = rag_service.ask("What were total assets?")

    assert response.insufficient_evidence is True
    assert response.faithfulness_verified is False
    assert response.citations == []
    assert response.faithfulness_errors == [
        "Faithfulness verification could not be completed."
    ]


def test_mixed_claim_verdicts_reject_entire_answer(
    rag_service,
    mock_dependencies,
    sample_context,
    valid_citation_result,
):
    generated_answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Total assets were $27,275,300.",
                citations=["E1"],
            ),
            AnswerClaim(
                text="Total liabilities were $24,664,500.",
                citations=["E2"],
            ),
        ],
        insufficient_evidence=False,
    )

    mock_dependencies["retrieval_service"].search.return_value = [Mock()]
    mock_dependencies["context_builder"].build.return_value = sample_context
    mock_dependencies["answer_generator"].generate.return_value = generated_answer
    mock_dependencies["citation_validator"].validate.return_value = (
        CitationValidationResult(
            is_valid=True,
            errors=[],
            valid_citations=["E1", "E2"],
            unknown_citations=[],
            duplicate_citations=[],
        )
    )

    mock_dependencies["faithfulness_verifier"].verify.return_value = (
        FaithfulnessReport(
            verifications=[
                ClaimVerification(
                    claim_index=0,
                    verdict="supported",
                    explanation="Evidence directly supports the claim.",
                ),
                ClaimVerification(
                    claim_index=1,
                    verdict="unsupported",
                    explanation="Evidence does not support this claim.",
                ),
            ]
        )
    )

    response = rag_service.ask("Compare assets and liabilities.")

    assert response.insufficient_evidence is True
    assert response.faithfulness_verified is False
    assert response.citations == []
    assert len(response.faithfulness_verifications) == 2
    assert len(response.faithfulness_errors) == 1

