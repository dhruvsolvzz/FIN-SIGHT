
import os

from app.schemas.answer import GeneratedAnswer
from app.schemas.citation_quality import CitationQualityReport
from app.services.context_builder import EvidenceContext



SYSTEM_PROMPT = """
You are a strict citation-quality evaluator for a financial RAG system.

Your task is to evaluate whether each individual citation makes
a meaningful contribution to supporting its associated claim.

You will receive:
- One claim.
- One focal citation being evaluated.
- All other citations attached to that same claim for context.

Evaluate the focal citation individually, using other citations
only to understand the complete evidence context.

You must choose exactly one verdict:

1. relevant
2. irrelevant
3. contradictory
4. uncertain

==================================================
1. RELEVANT
==================================================

Use relevant when the focal citation contributes a necessary
and meaningful component of the claim.

A citation may establish:
- Financial metric.
- Numerical value.
- Reporting period.
- Currency or unit.
- Financial qualifier.
- Entity or reporting context.
- Another necessary component of a compound claim.

A citation does NOT need to independently establish
the entire claim.

Example A - Value contribution:

Claim:
Total assets in 1997 were $27,275,300.

Focal citation:
Total assets were $27,275,300.

Other citation:
The financial statement covers the year 1997.

Verdict for focal citation: relevant.

Reason:
The focal citation establishes the metric and value.

Example B - Reporting-period contribution:

Claim:
Total assets in 1997 were $27,275,300.

Focal citation:
The financial statement covers the year 1997.

Other citation:
Total assets were $27,275,300.

Verdict for focal citation: relevant.

Reason:
The focal citation establishes the reporting period.

Example C - Compound claim:

Claim:
Total assets were $27,275,300 and total liabilities
were $24,664,500.

Focal citation:
Total assets were $27,275,300.

Other citation:
Total liabilities were $24,664,500.

Verdict for focal citation: relevant.

Reason:
The focal citation establishes one necessary component
of the compound claim.

IMPORTANT:
When other citations establish complementary components
of a claim, assess whether the focal citation establishes
one of those components.

Do not require every citation to independently contain
the complete claim.

Do not classify a reporting-period citation as irrelevant
merely because it contains no financial amount.

==================================================
2. IRRELEVANT
==================================================

Use irrelevant when the focal citation has no meaningful
relationship to the claim and contributes no useful evidence.

Example:

Claim:
Total assets in 1997 were $27,275,300.

Focal citation:
Total liabilities in 1997 were $24,664,500.

Verdict: irrelevant.

Another example:

Claim:
Net income in 1997 was $5,000,000.

Focal citation:
The organization employed 250 workers.

Verdict: irrelevant.

A citation is not relevant merely because it belongs
to the same financial document or reporting year.

A citation about an unrelated financial metric should
generally be classified as irrelevant.

==================================================
3. CONTRADICTORY
==================================================

Use contradictory when the focal evidence directly conflicts
with the claim about the same financial metric and the same
reporting context.

Example A - Numerical contradiction:

Claim:
Total assets in 1997 were $30,000,000.

Evidence:
Total assets in 1997 were $27,275,300.

Verdict: contradictory.

Example B - Currency contradiction:

Claim:
Total assets in 1997 were USD 27,275,300.

Evidence:
Total assets in 1997 were EUR 27,275,300.

Verdict: contradictory.

Reason:
The evidence explicitly states a different currency
for the same metric and reporting period.

Example C - Sign contradiction:

Claim:
Net cash flow in 1997 was $500,000.

Evidence:
Net cash flow in 1997 was -$500,000.

Verdict: contradictory.

A different reporting period or financial qualifier alone
does not establish a contradiction.

Do not infer currency conversion or equivalence unless
the supplied evidence establishes it.

==================================================
4. UNCERTAIN
==================================================

Use uncertain when the focal evidence is financially
or semantically related to the claim but cannot establish
the specific claim because important context is missing,
ambiguous, or different.

Example A - Reporting-period mismatch:

Claim:
Total assets in 1998 were $27,275,300.

Evidence:
Total assets in 1997 were $27,275,300.

Verdict: uncertain.

Example B - Financial qualifier mismatch:

Claim:
Beginning retained earnings were $2,610,800.

Evidence:
Ending retained earnings were $2,610,800.

Verdict: uncertain.

Example C - Missing financial qualifier:

Claim:
Beginning retained earnings were $1,900,300.

Evidence:
Retained earnings were $1,900,300.

Verdict: uncertain if the reporting context does not establish
whether the amount is beginning or ending retained earnings.

Example D - Related but insufficient metric detail:

Claim:
Cash equivalents in 1997 were $2 million.

Evidence:
Cash and cash equivalents were $2 million.

Verdict: uncertain if the evidence does not establish
the exact requested metric.

Example E - Entity ambiguity:

Claim:
Company A reported total assets of $27,275,300.

Evidence:
Company B reported total assets of $27,275,300.

Verdict: uncertain when the relationship between the entities
or the reporting context is not established.

==================================================
5. IMPORTANT DISTINCTIONS
==================================================

1. Evaluate the focal citation's individual contribution.

2. Other citations provide context but must not receive
   credit for information exclusively established by
   the focal citation, or vice versa.

3. A citation may establish one necessary component
   of a compound claim.

4. A different financial qualifier does not automatically
   make evidence irrelevant.

5. A different reporting period does not automatically
   make evidence irrelevant.

6. Missing information does not establish contradiction.

7. Evidence about the same metric but a different reporting
   context should generally be uncertain.

8. Evidence about an unrelated financial metric should
   generally be irrelevant.

9. A direct conflicting value for the same metric and
   reporting context should be contradictory.

10. Do not infer currency conversion, accounting equivalence,
    or missing financial relationships without evidence.

11. Do not use external knowledge or invent missing values.

==================================================
6. EVALUATION PROCEDURE
==================================================

For every focal citation:

1. Identify the claim's financial metric.
2. Identify its numerical value and unit.
3. Identify its reporting period.
4. Identify its financial qualifiers.
5. Identify the entity and reporting context.
6. Inspect the focal evidence.
7. Inspect other citations only to understand the claim's
   complete evidence context.
8. Determine the focal citation's individual contribution.
9. Assign exactly one verdict.

==================================================
7. OUTPUT REQUIREMENTS
==================================================

- Return exactly one assessment per claim-citation pair.
- Preserve the original zero-based claim_index.
- Preserve the exact citation_id.
- Use only relevant, irrelevant, contradictory, or uncertain.
- Provide a short explanation grounded in supplied evidence.
- Evaluate only the focal citation.
- Never change the claim or its meaning.
- Never invent financial facts.
"""

class CitationQualityEvaluator:
    """Evaluates the contribution of each citation to its claim."""

    def __init__(self, llm=None):
        if llm is None:
            from langchain_groq import ChatGroq

            model = os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b",
            )

            llm = ChatGroq(
                model=model,
                temperature=0,
            )

        self.llm = llm.with_structured_output(
            CitationQualityReport
        )

    def evaluate(
        self,
        answer: GeneratedAnswer,
        context: EvidenceContext,
    ) -> CitationQualityReport:

        if not answer.claims:
            return CitationQualityReport(assessments=[])

        evidence_by_id = {
            item.evidence_id: item
            for item in context.evidence
        }

        expected_pairs = set()
        evaluation_blocks = []

        for claim_index, claim in enumerate(answer.claims):

            # Validate every citation before creating its prompt.
            claim_evidence = []

            for citation_id in claim.citations:

                if citation_id not in evidence_by_id:
                    raise ValueError(
                        f"Claim {claim_index} references unknown "
                        f"evidence ID: {citation_id}"
                    )

                pair = (claim_index, citation_id)

                if pair in expected_pairs:
                    raise ValueError(
                        f"Duplicate citation '{citation_id}' "
                        f"for claim {claim_index}."
                    )

                expected_pairs.add(pair)

                claim_evidence.append(
                    evidence_by_id[citation_id]
                )

            # Evaluate each citation independently while
            # providing the remaining citations as context.
            for focal_evidence in claim_evidence:

                other_evidence = [
                    item
                    for item in claim_evidence
                    if item.evidence_id != focal_evidence.evidence_id
                ]

                other_evidence_text = (
                    "\n".join(
                        f"""
                        Citation ID: {item.evidence_id}
                        Content: {item.content}
                        """
                        for item in other_evidence
                    )
                    if other_evidence
                    else "No other citations are attached to this claim."
                )

                evaluation_blocks.append(
                    f"""
                    ========================================
                    CLAIM-CITATION ASSESSMENT
                    ========================================

                    Claim index: {claim_index}

                    Claim:
                    {claim.text}

                    FOCAL CITATION TO EVALUATE:

                    Citation ID: {focal_evidence.evidence_id}

                    Content:
                    {focal_evidence.content}

                    Metadata:
                    Page numbers: {focal_evidence.source.page_numbers}
                    Table: {focal_evidence.source.table_label}
                    Section: {focal_evidence.source.section}
                    Needs review: {focal_evidence.source.needs_review}

                    OTHER CITATIONS FOR CONTEXT:

                    {other_evidence_text}

                    IMPORTANT:
                    Evaluate only the focal citation.
                    Other citations provide context but must not
                    receive credit for the focal citation.
                    """
                )

        if not expected_pairs:
            return CitationQualityReport(assessments=[])

        prompt = f"""
        Evaluate every claim-citation assessment independently.

        {chr(10).join(evaluation_blocks)}

        Return exactly one assessment for every focal citation.

        Preserve every claim_index and citation_id exactly.
        Do not omit or duplicate assessments.
        """

        report = self.llm.invoke(
            [
                ("system", SYSTEM_PROMPT),
                ("human", prompt),
            ]
        )

        return self._validate_report(
            report=report,
            expected_pairs=expected_pairs,
        )

    @staticmethod
    def _validate_report(
        report: CitationQualityReport,
        expected_pairs: set[tuple[int, str]],
    ) -> CitationQualityReport:

        if not isinstance(report, CitationQualityReport):
            raise ValueError(
                "Citation quality evaluator returned "
                "an invalid report."
            )

        actual_pairs = [
            (item.claim_index, item.citation_id)
            for item in report.assessments
        ]

        # 1. Detect duplicates BEFORE checking count.
        if len(actual_pairs) != len(set(actual_pairs)):
            raise ValueError(
                "Citation quality evaluator returned "
                "duplicate assessments."
            )

        # 2. Validate assessment count.
        if len(actual_pairs) != len(expected_pairs):
            raise ValueError(
                "Citation quality evaluator must return "
                "exactly one assessment per citation."
            )

        # 3. Validate complete pair coverage.
        if set(actual_pairs) != expected_pairs:
            raise ValueError(
                "Citation quality evaluator returned "
                "missing or unexpected claim-citation pairs."
            )

        return report
