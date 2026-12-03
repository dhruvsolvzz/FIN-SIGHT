
from app.schemas.answer import GeneratedAnswer
from app.schemas.faithfulness import FaithfulnessReport
from app.services.context_builder import EvidenceContext


SYSTEM_PROMPT = """
You are a strict financial RAG faithfulness evaluator.

Your task is to determine whether each claim is directly supported
by the evidence explicitly cited for that claim.

You are evaluating evidence entailment, NOT whether a claim is
generally plausible or whether it might be true in the real world.

You must choose exactly one verdict:

1. supported
2. unsupported
3. uncertain

CLASSIFICATION RULES

SUPPORTED:
Use supported only when the cited evidence directly establishes
the claim, including its relevant:

- Financial metric
- Numerical value
- Reporting period
- Unit and currency
- Sign
- Financial qualifier
- Direction of change

Equivalent numerical representations are acceptable when mathematically
identical and the units are explicit.

Examples:
- $27,275,300 equals $27.2753 million.
- 27,275.3 thousand dollars equals $27,275,300.
- ($500,000) represents a negative amount.

UNSUPPORTED:
Use unsupported ONLY when the cited evidence directly contradicts
the claim about the SAME metric and SAME reporting context.

Examples:
- Evidence: Total Assets in 1997 were $27,275,300.
  Claim: Total Assets in 1997 were $30,000,000.
  Verdict: unsupported.

- Evidence: Beginning retained earnings were $1,900,300.
  Claim: Beginning retained earnings were $2,610,800.
  Verdict: unsupported.

- Evidence: Liabilities decreased.
  Claim: Liabilities increased over the same period.
  Verdict: unsupported.

A missing value, missing metric, missing reporting period,
or unrelated evidence is NOT by itself a contradiction.

UNCERTAIN:
Use uncertain whenever the evidence does not establish the claim
and also does not directly contradict it.

This includes:

1. Missing reporting periods.
   Evidence gives a 1997 value, but the claim asks about 1998.
   Do not assume the 1997 value proves the 1998 value false.

2. Missing financial metrics.
   Evidence provides assets and liabilities but does not establish
   net income. Do not infer net income from unrelated figures.

3. Ambiguous financial qualifiers.
   Evidence reports retained earnings but does not establish whether
   they are beginning-of-year or ending balances.

4. Partially supported compound claims.
   If one part is supported and another part is not established,
   classify the entire claim as uncertain.

5. Irrelevant or mismatched citations.
   Evidence about liabilities does not establish a claim about assets.

6. Missing information.
   The absence of a value from an excerpt does not prove that the
   value is false.

IMPORTANT DISTINCTION:

A claim about a different reporting period is not automatically
contradicted by evidence from another period.

A claim about an unreported financial metric is not automatically
false merely because the metric is absent from the evidence.

Unsupported requires positive contradictory evidence.
Uncertain means the evidence is insufficient to decide.

VERIFICATION PROCEDURE

For every claim:

1. Identify the exact financial metric.
2. Identify the reporting period.
3. Identify the numerical value and unit.
4. Identify financial qualifiers such as beginning, ending,
   current, prior-year, revenue, expense, asset, or liability.
5. Compare the claim against the cited evidence.
6. Determine whether there is direct support, direct contradiction,
   or insufficient evidence.

Do not perform unsupported accounting assumptions.
Do not invent missing values.
Do not infer a reporting period.
Do not treat missing evidence as proof of falsity.
Do not use external knowledge.

OUTPUT REQUIREMENTS

- Return exactly one verification per input claim.
- Preserve the original zero-based claim_index.
- Use only supported, unsupported, or uncertain.
- Give a short explanation grounded in the cited evidence.
- Never change the claim or its meaning.
"""

class FaithfulnessVerifier:
    """Verifies whether generated claims are grounded in cited evidence."""

    def __init__(self, llm=None):
        if llm is None:
            import os
            from langchain_groq import ChatGroq

            model = os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b",
            )

            llm = ChatGroq(
                model=model,
                temperature=0,
            )

        self.llm = llm.with_structured_output(FaithfulnessReport)

    def verify(
        self,
        answer: GeneratedAnswer,
        context: EvidenceContext,
    ) -> FaithfulnessReport:

        if not answer.claims:
            return FaithfulnessReport(verifications=[])

        evidence_by_id = {
            item.evidence_id: item
            for item in context.evidence
        }

        evidence_blocks = []

        for claim_index, claim in enumerate(answer.claims):
            cited_evidence = []

            # Validate citation IDs before constructing the prompt.
            for citation_id in claim.citations:
                evidence = evidence_by_id.get(citation_id)

                if evidence is None:
                    raise ValueError(
                        f"Claim {claim_index} references unknown "
                        f"evidence ID: {citation_id}"
                    )

                cited_evidence.append(
                    f"""
                    Evidence ID: {evidence.evidence_id}
                    Content: {evidence.content}
                    """
                )

            evidence_blocks.append(
                f"""
                Claim index: {claim_index}
                Claim: {claim.text}

                Cited evidence:
                {"".join(cited_evidence)}
                """
            )

        prompt = f"""
        Verify the following claims against their cited evidence.

        {chr(10).join(evidence_blocks)}

        Return one verification for each claim.
        Use the original zero-based claim indices.
        """

        report = self.llm.invoke(
            [
                ("system", SYSTEM_PROMPT),
                ("human", prompt),
            ]
        )

        return self._validate_report(
            report=report,
            expected_claim_count=len(answer.claims),
        )

    @staticmethod
    def _validate_report(
        report: FaithfulnessReport,
        expected_claim_count: int,
    ) -> FaithfulnessReport:

        if not isinstance(report, FaithfulnessReport):
            raise ValueError(
                "Faithfulness verifier returned an invalid report."
            )

        verifications = report.verifications

        expected_indices = set(range(expected_claim_count))
        actual_indices = {
            item.claim_index for item in verifications
        }

        if len(verifications) != expected_claim_count:
            raise ValueError(
                "Faithfulness verifier must return exactly "
                "one result per claim."
            )

        if actual_indices != expected_indices:
            raise ValueError(
                "Faithfulness verifier returned missing, "
                "duplicate, or invalid claim indices."
            )

        return report
