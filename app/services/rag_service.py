
from app.schemas.rag import RAGResponse

from app.services.retrieval_service import RetrievalService
from app.services.context_builder import ContextBuilder
from app.services.answer_generator import AnswerGenerator
from app.services.citation_validator import CitationValidator
from app.services.faithfulness_verifier import FaithfulnessVerifier

from app.core.logging import get_logger


logger = get_logger(__name__)


class RAGService:
    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_builder: ContextBuilder,
        answer_generator: AnswerGenerator,
        citation_validator: CitationValidator,
        faithfulness_verifier: FaithfulnessVerifier,
    ) -> None:

        self.retrieval_service = retrieval_service
        self.context_builder = context_builder
        self.answer_generator = answer_generator
        self.citation_validator = citation_validator
        self.faithfulness_verifier = faithfulness_verifier

    @staticmethod
    def _format_claims(claims) -> str:

        formatted_claims = []

        for claim in claims:

            citation_text = " ".join(
                f"【{citation_id}】"
                for citation_id in claim.citations
            )

            formatted_claim = claim.text.strip()

            if citation_text:
                formatted_claim = f"{formatted_claim} {citation_text}"

            formatted_claims.append(formatted_claim)

        return "\n\n".join(formatted_claims)

    def ask(
        self,
        question: str,
        top_k: int = 5,
        document_id: str | None = None,
        table_index: int | None = None,
        section: str | None = None,
        page_number: int | None = None,
        chunk_type: str | None = None,
        include_review: bool = False,
    ) -> RAGResponse:

        # 1. Validate question
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be greater than or equal to 1.")

        question = question.strip()

        # 2. Retrieve evidence
        retrieval_results = self.retrieval_service.search(
            query=question,
            top_k=top_k,
            document_id=document_id,
            table_index=table_index,
            section=section,
            page_number=page_number,
            chunk_type=chunk_type,
            include_review=include_review,
        )

        # 3. Build context
        context = self.context_builder.build(
            question=question,
            retrieval_results=retrieval_results,
        )

        # 4. Generate structured claims
        generated_answer = self.answer_generator.generate(context)

        # 5. Validate citation structure
        validation = self.citation_validator.validate(
            answer=generated_answer,
            context=context,
        )

        if not validation.is_valid:
            return RAGResponse(
                answer=(
                    "I couldn't verify the citations for this answer. "
                    "Please try asking the question again."
                ),
                citations=[],
                insufficient_evidence=True,
                citation_valid=False,
                citation_errors=validation.errors,
                faithfulness_verified=None,
                faithfulness_verifications=[],
                faithfulness_errors=[],
                evidence=context.evidence,
                retrieval_count=len(retrieval_results),
            )

        # 6. Handle insufficient evidence
        if generated_answer.insufficient_evidence:
            return RAGResponse(
                answer=(
                    "I couldn't find sufficient evidence "
                    "in the available documents to answer this question."
                ),
                citations=[],
                insufficient_evidence=True,
                citation_valid=True,
                citation_errors=[],
                faithfulness_verified=None,
                faithfulness_verifications=[],
                faithfulness_errors=[],
                evidence=context.evidence,
                retrieval_count=len(retrieval_results),
            )

        # 7. Verify claims against their cited evidence
        try:
            faithfulness_report = self.faithfulness_verifier.verify(
                answer=generated_answer,
                context=context,
            )

        except Exception:
            logger.exception(
                "Faithfulness verification failed. "
                "Rejecting generated answer."
            )

            return RAGResponse(
                answer=(
                    "I couldn't verify the factual accuracy of this answer. "
                    "Please try again."
                ),
                citations=[],
                insufficient_evidence=True,
                citation_valid=True,
                citation_errors=[],
                faithfulness_verified=False,
                faithfulness_verifications=[],
                faithfulness_errors=[
                    "Faithfulness verification could not be completed."
                ],
                evidence=context.evidence,
                retrieval_count=len(retrieval_results),
            )

        # 8. Reject unsupported or uncertain claims
        all_claims_supported = all(
            item.verdict == "supported"
            for item in faithfulness_report.verifications
        )

        if not all_claims_supported:

            logger.warning(
                "Faithfulness verification rejected the generated answer."
            )

            return RAGResponse(
                answer=(
                    "I found relevant information, but could not verify "
                    "every factual claim against the cited evidence. "
                    "Please refine your question."
                ),
                citations=[],
                insufficient_evidence=True,
                citation_valid=True,
                citation_errors=[],
                faithfulness_verified=False,
                faithfulness_verifications=(
                    faithfulness_report.verifications
                ),
                faithfulness_errors=[
                    (
                        f"Claim {item.claim_index}: {item.verdict} - "
                        f"{item.explanation}"
                    )
                    for item in faithfulness_report.verifications
                    if item.verdict != "supported"
                ],
                evidence=context.evidence,
                retrieval_count=len(retrieval_results),
            )

        # 9. All claims passed verification
        final_answer = self._format_claims(
            generated_answer.claims
        )

        return RAGResponse(
            answer=final_answer,
            citations=validation.valid_citations,
            insufficient_evidence=False,
            citation_valid=True,
            citation_errors=[],
            faithfulness_verified=True,
            faithfulness_verifications=(
                faithfulness_report.verifications
            ),
            faithfulness_errors=[],
            evidence=context.evidence,
            retrieval_count=len(retrieval_results),
        )
