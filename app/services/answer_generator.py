
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from app.schemas.answer import GeneratedAnswer
from app.services.context_builder import EvidenceContext


load_dotenv()


SYSTEM_PROMPT = """
FINANCIAL METRIC PRESERVATION:
1. Preserve the complete metric name exactly as represented in the evidence.
2. Never remove qualifiers such as:
   - Beginning of Year
   - End of Year
   - Current Year
   - Prior Year
   - Total
3. Never present a qualified metric as an unqualified metric.
4. Preserve the reporting context, including table name and section,
   whenever it affects interpretation.

AMBIGUITY HANDLING:
1. If the question is ambiguous and the evidence contains multiple
   plausible interpretations, explicitly explain the distinction.
2. Do not silently choose one interpretation.
3. If the evidence contains only one interpretation, state that
   interpretation explicitly rather than implying it is exhaustive.
4. Ask for clarification when the available evidence cannot resolve
   the ambiguity.

ANSWER FAITHFULNESS:
1. Every factual statement must be supported by supplied evidence.
2. Do not invent accounting relationships or assumptions.
3. Preserve the original numbers, signs, and units.
4. Never treat retrieval similarity scores as evidence of factual truth.
"""


class AnswerGenerator:
    """Generates evidence-grounded financial answers using Groq."""

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float = 0,
        llm=None,
    ):
        self.model_name = (
            model_name
            or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        )

        self.llm = llm or ChatGroq(
            model=self.model_name,
            temperature=temperature,
            max_retries=2,
        )

        self.structured_llm = self.llm.with_structured_output(
            GeneratedAnswer
        )

    def generate(
        self,
        context: EvidenceContext,
    ) -> GeneratedAnswer:

        if not context.evidence:
            return GeneratedAnswer(
                answer="I could not find sufficient evidence in the document to answer this question.",
                citations=[],
                insufficient_evidence=True,
            )

        evidence_blocks = []

        for item in context.evidence:
            source = item.source

            evidence_blocks.append(
                f"""
Evidence ID: {item.evidence_id}
Content: {item.content}

Source:
Document ID: {source.document_id}
Chunk ID: {source.chunk_id}
Pages: {source.page_numbers}
Table: {source.table_label}
Table Index: {source.table_index}
Row Index: {source.row_index}
Section: {source.section}
Parent Label: {source.parent_label}
Needs Review: {source.needs_review}
"""
            )

        evidence_text = "\n---\n".join(evidence_blocks)

        user_prompt = f"""
QUESTION:
{context.question}

FINANCIAL EVIDENCE:
{evidence_text}

Answer the question using only the financial evidence above.

Return citations using only the supplied evidence IDs.
"""

        response = self.structured_llm.invoke(
            [
                ("system", SYSTEM_PROMPT),
                ("human", user_prompt),
            ]
        )

        return response
