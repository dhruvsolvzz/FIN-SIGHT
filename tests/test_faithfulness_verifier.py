
import pytest
from unittest.mock import MagicMock

from app.schemas.answer import AnswerClaim, GeneratedAnswer
from app.schemas.faithfulness import (
    ClaimVerification,
    FaithfulnessReport,
)
from app.services.context_builder import ContextBuilder
from app.services.faithfulness_verifier import FaithfulnessVerifier


@pytest.fixture
def context():
    fake_results = [
        MagicMock(
            chunk_id="chunk-1",
            score=0.95,
            content="Total assets in 1997 were $27,275,300.",
            document_id="doc-1",
            chunk_type="table_row",
            page_numbers=[3],
            table_index=1,
            row_index=10,
            table_label="Balance Sheet",
            section="ASSETS",
            parent_label=None,
            needs_review=False,
            payload={},
        ),
        MagicMock(
            chunk_id="chunk-2",
            score=0.90,
            content="Total liabilities in 1997 were $24,664,500.",
            document_id="doc-1",
            chunk_type="table_row",
            page_numbers=[3],
            table_index=1,
            row_index=16,
            table_label="Balance Sheet",
            section="LIABILITIES",
            parent_label=None,
            needs_review=False,
            payload={},
        ),
    ]

    return ContextBuilder().build(
        question="What were total assets and liabilities in 1997?",
        retrieval_results=fake_results,
    )


@pytest.fixture
def answer():
    return GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Total assets in 1997 were $27,275,300.",
                citations=["E1"],
            ),
            AnswerClaim(
                text="Total liabilities in 1997 were $24,664,500.",
                citations=["E2"],
            ),
        ],
        insufficient_evidence=False,
    )


def make_verifier(report):
    fake_llm = MagicMock()
    fake_llm.with_structured_output.return_value = fake_llm
    fake_llm.invoke.return_value = report

    return FaithfulnessVerifier(llm=fake_llm), fake_llm


def test_verify_supported_claims(context, answer):
    report = FaithfulnessReport(
        verifications=[
            ClaimVerification(
                claim_index=0,
                verdict="supported",
                explanation="The evidence reports the exact asset amount.",
            ),
            ClaimVerification(
                claim_index=1,
                verdict="supported",
                explanation="The evidence reports the exact liability amount.",
            ),
        ]
    )

    verifier, fake_llm = make_verifier(report)

    result = verifier.verify(answer, context)

    assert len(result.verifications) == 2
    assert result.verifications[0].verdict == "supported"
    assert result.verifications[1].verdict == "supported"
    fake_llm.invoke.assert_called_once()


def test_verify_unsupported_claim(context, answer):
    report = FaithfulnessReport(
        verifications=[
            ClaimVerification(
                claim_index=0,
                verdict="unsupported",
                explanation="The cited evidence does not support this claim.",
            ),
            ClaimVerification(
                claim_index=1,
                verdict="supported",
                explanation="The evidence reports this amount.",
            ),
        ]
    )

    verifier, _ = make_verifier(report)

    result = verifier.verify(answer, context)

    assert result.verifications[0].verdict == "unsupported"


def test_verify_uncertain_claim(context, answer):
    report = FaithfulnessReport(
        verifications=[
            ClaimVerification(
                claim_index=0,
                verdict="uncertain",
                explanation="The evidence is ambiguous.",
            ),
            ClaimVerification(
                claim_index=1,
                verdict="supported",
                explanation="The evidence reports this amount.",
            ),
        ]
    )

    verifier, _ = make_verifier(report)

    result = verifier.verify(answer, context)

    assert result.verifications[0].verdict == "uncertain"


def test_reject_missing_verification(context, answer):
    report = FaithfulnessReport(
        verifications=[
            ClaimVerification(
                claim_index=0,
                verdict="supported",
                explanation="Supported.",
            )
        ]
    )

    verifier, _ = make_verifier(report)

    with pytest.raises(ValueError, match="exactly one result"):
        verifier.verify(answer, context)


def test_reject_duplicate_claim_indices(context, answer):
    report = FaithfulnessReport(
        verifications=[
            ClaimVerification(
                claim_index=0,
                verdict="supported",
                explanation="Supported.",
            ),
            ClaimVerification(
                claim_index=0,
                verdict="supported",
                explanation="Duplicate index.",
            ),
        ]
    )

    verifier, _ = make_verifier(report)

    with pytest.raises(ValueError, match="duplicate"):
        verifier.verify(answer, context)


def test_empty_answer_skips_llm(context):
    answer = GeneratedAnswer(
        claims=[],
        insufficient_evidence=True,
    )

    fake_llm = MagicMock()
    verifier = FaithfulnessVerifier(llm=fake_llm)

    result = verifier.verify(answer, context)

    assert result.verifications == []
    fake_llm.invoke.assert_not_called()




def test_reject_unknown_citation_before_llm_call(context):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Total assets in 1997 were $27,275,300.",
                citations=["E99"],
            )
        ],
        insufficient_evidence=False,
    )

    fake_llm = MagicMock()
    verifier = FaithfulnessVerifier(llm=fake_llm)

    with pytest.raises(
        ValueError,
        match="unknown evidence ID: E99",
    ):
        verifier.verify(answer, context)

    # Invalid citations must never reach the LLM.
    fake_llm.invoke.assert_not_called()
