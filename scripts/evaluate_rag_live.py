
from app.core.config import get_settings
from app.core.logging import setup_logging

from app.services.qdrant_store import QdrantStore
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService
from app.services.context_builder import ContextBuilder
from app.services.answer_generator import AnswerGenerator
from app.services.citation_validator import CitationValidator
from app.services.faithfulness_verifier import FaithfulnessVerifier
from app.services.rag_service import RAGService


TEST_CASES = [
    {
        "name": "Total assets",
        "question": "What were total assets in 1997?",
        "expected_value": "$27,275,300",
    },
    {
        "name": "Total liabilities",
        "question": "What were total liabilities in 1997?",
        "expected_value": "$24,664,500",
    },
    {
        "name": "Beginning retained earnings",
        "question": "What was beginning retained earnings in 1997?",
        "expected_value": "$1,900,300",
    },
    {
        "name": "Ambiguous retained earnings",
        "question": "What was retained earnings in 1997?",
        "expected_value": "Ambiguous: source contains multiple figures",
    },
    {
        "name": "Unsupported reporting period",
        "question": "What were total assets in 1998?",
        "expected_value": "Insufficient evidence",
    },
]


def build_rag_service():
    store = QdrantStore()

    embedding_service = EmbeddingService()

    retrieval_service = RetrievalService(
        store=store,
        embedding_service=embedding_service,
    )

    context_builder = ContextBuilder()

    answer_generator = AnswerGenerator(
        model_name=get_settings().groq_model,
    )

    citation_validator = CitationValidator()

    faithfulness_verifier = FaithfulnessVerifier()

    rag_service = RAGService(
        retrieval_service=retrieval_service,
        context_builder=context_builder,
        answer_generator=answer_generator,
        citation_validator=citation_validator,
        faithfulness_verifier=faithfulness_verifier,
    )

    return store, rag_service


def run_evaluation():
    setup_logging()

    store, rag_service = build_rag_service()

    try:
        print("\n" + "=" * 75)
        print("FINSIGHT - LIVE RAG FAITHFULNESS EVALUATION")
        print("=" * 75)

        for index, test_case in enumerate(TEST_CASES, start=1):

            print(f"\n\nTEST CASE {index}: {test_case['name']}")
            print("-" * 75)

            print(f"Question: {test_case['question']}")
            print(f"Expected: {test_case['expected_value']}")

            response = rag_service.ask(
                question=test_case["question"],
                top_k=10,
            )

            print("\nGenerated answer:")
            print(response.answer)

            print("\nCitation validation:")
            print(f"Valid: {response.citation_valid}")
            print(f"Citations: {response.citations}")

            print("\nFaithfulness verification:")
            print(f"Verified: {response.faithfulness_verified}")

            if response.faithfulness_verifications:
                for verification in response.faithfulness_verifications:
                    print(
                        f"\nClaim index: {verification.claim_index}"
                        f"\nVerdict: {verification.verdict}"
                        f"\nExplanation: {verification.explanation}"
                    )

            if response.faithfulness_errors:
                print("\nFaithfulness errors:")
                for error in response.faithfulness_errors:
                    print(f"- {error}")

            print("\nOther metrics:")
            print(f"Insufficient evidence: {response.insufficient_evidence}")
            print(f"Retrieved chunks: {response.retrieval_count}")

            print("\n" + "-" * 75)

    finally:
        store.close()
        print("\nQdrant connection closed.")


if __name__ == "__main__":
    run_evaluation()
