
from app.schemas.rag import RAGResponse
from app.services.retrieval_service import RetrievalService
from app.services.context_builder import ContextBuilder
from app.services.answer_generator import AnswerGenerator
from app.services.citation_validator import CitationValidator


class RAGService:
    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_builder: ContextBuilder,
        answer_generator: AnswerGenerator,
        citation_validator: CitationValidator,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.context_builder = context_builder
        self.answer_generator = answer_generator
        self.citation_validator = citation_validator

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

        # 1. Validate the question
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be greater than or equal to 1.")

        question = question.strip()

        # 2. Retrieve relevant chunks from Qdrant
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

        # 3. Build evidence context
        context = self.context_builder.build(
            question=question,
            retrieval_results=retrieval_results,
        )

        # 4. Generate a structured answer
        generated_answer = self.answer_generator.generate(context)

        # 5. Validate citations against retrieved evidence
        validation = self.citation_validator.validate(
            answer=generated_answer,
            context=context,
        )

        # 6. Fail closed if citation validation fails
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
                evidence=context.evidence,
                retrieval_count=len(retrieval_results),
            )

        # 7. Return validated response
        return RAGResponse(
            answer=generated_answer.answer,
            citations=validation.valid_citations,
            insufficient_evidence=generated_answer.insufficient_evidence,
            citation_valid=True,
            citation_errors=[],
            evidence=context.evidence,
            retrieval_count=len(retrieval_results),
        )
