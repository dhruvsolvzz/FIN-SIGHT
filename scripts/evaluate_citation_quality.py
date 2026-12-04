
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from app.schemas.answer import AnswerClaim, GeneratedAnswer
from app.services.context_builder import (
    EvidenceContext,
    EvidenceItem,
    EvidenceSource,
)
from app.services.citation_quality_evaluator import (
    CitationQualityEvaluator,
)

load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

LABELS = [
    "relevant",
    "irrelevant",
    "contradictory",
    "uncertain",
]


# ============================================================
# DATA MODELS
# ============================================================

@dataclass
class CitationCase:
    name: str
    claim: str
    evidence: dict[str, str]
    expected: dict[str, str]


@dataclass
class MultiClaimCase:
    name: str
    claims: list[str]
    evidence: dict[str, str]
    citations: list[list[str]]
    expected: dict[tuple[int, str], str]


# ============================================================
# SINGLE-CLAIM BENCHMARK
# ============================================================

CASES = [
    # --------------------------------------------------------
    # Original benchmark
    # --------------------------------------------------------

    CitationCase(
        name="correct_supporting_citation",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "Total assets in 1997 were $27,275,300."
        },
        expected={"E1": "relevant"},
    ),

    CitationCase(
        name="value_and_period_from_separate_sources",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "Total assets were $27,275,300.",
            "E2": "The financial statement reports the figures for 1997.",
        },
        expected={
            "E1": "relevant",
            "E2": "relevant",
        },
    ),

    CitationCase(
        name="irrelevant_liabilities_citation",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "Total assets in 1997 were $27,275,300.",
            "E2": "Total liabilities in 1997 were $24,664,500.",
        },
        expected={
            "E1": "relevant",
            "E2": "irrelevant",
        },
    ),

    CitationCase(
        name="contradictory_financial_value",
        claim="Total assets in 1997 were $30,000,000.",
        evidence={
            "E1": "Total assets in 1997 were $27,275,300.",
        },
        expected={"E1": "contradictory"},
    ),

    CitationCase(
        name="entirely_unrelated_evidence",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "The organization employed 250 workers in 1997.",
        },
        expected={"E1": "irrelevant"},
    ),

    CitationCase(
        name="same_metric_different_year",
        claim="Total assets in 1998 were $27,275,300.",
        evidence={
            "E1": "Total assets in 1997 were $27,275,300.",
        },
        expected={"E1": "uncertain"},
    ),

    CitationCase(
        name="same_metric_different_financial_qualifier",
        claim="Beginning retained earnings were $2,610,800.",
        evidence={
            "E1": "Ending retained earnings were $2,610,800.",
        },
        expected={"E1": "uncertain"},
    ),

    CitationCase(
        name="all_citations_irrelevant",
        claim="Net income in 1997 was $5,000,000.",
        evidence={
            "E1": "Total assets in 1997 were $27,275,300.",
            "E2": "Total liabilities in 1997 were $24,664,500.",
        },
        expected={
            "E1": "irrelevant",
            "E2": "irrelevant",
        },
    ),

    # --------------------------------------------------------
    # Financial precision and formatting
    # --------------------------------------------------------

    CitationCase(
        name="equivalent_number_formatting",
        claim="Total assets were $27,275,300.",
        evidence={
            "E1": "Total assets were $27.2753 million.",
        },
        expected={"E1": "relevant"},
    ),

    CitationCase(
        name="decimal_precision_mismatch",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "Total assets in 1997 were $27,275,301.",
        },
        expected={"E1": "contradictory"},
    ),

    CitationCase(
        name="negative_value_sign_mismatch",
        claim="Net cash flow in 1997 was $500,000.",
        evidence={
            "E1": "Net cash flow in 1997 was -$500,000.",
        },
        expected={"E1": "contradictory"},
    ),

    CitationCase(
        name="parentheses_negative_value",
        claim="Net cash flow in 1997 was -$500,000.",
        evidence={
            "E1": "Net cash flow in 1997 was ($500,000).",
        },
        expected={"E1": "relevant"},
    ),

    CitationCase(
        name="currency_mismatch",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "Total assets in 1997 were EUR 27,275,300.",
        },
        expected={"E1": "uncertain"},
    ),

    CitationCase(
        name="unit_mismatch",
        claim="Total assets in 1997 were $27.2753 million.",
        evidence={
            "E1": "Total assets in 1997 were $27,275.3 thousand.",
        },
        expected={"E1": "relevant"},
    ),

    # --------------------------------------------------------
    # Financial metric distinctions
    # --------------------------------------------------------

    CitationCase(
        name="revenue_vs_net_income",
        claim="Net income in 1997 was $5,000,000.",
        evidence={
            "E1": "Total revenue in 1997 was $5,000,000.",
        },
        expected={"E1": "irrelevant"},
    ),

    CitationCase(
        name="current_assets_vs_total_assets",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "Current assets in 1997 were $27,275,300.",
        },
        expected={"E1": "uncertain"},
    ),

    CitationCase(
        name="cash_vs_cash_equivalents",
        claim="Cash in 1997 was $2,000,000.",
        evidence={
            "E1": "Cash and cash equivalents in 1997 were $2,000,000.",
        },
        expected={"E1": "uncertain"},
    ),

    CitationCase(
        name="unrelated_financial_metric",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "Operating expenses in 1997 were $8,500,000.",
        },
        expected={"E1": "irrelevant"},
    ),

    CitationCase(
        name="wrong_entity",
        claim="Company A reported total assets of $27,275,300.",
        evidence={
            "E1": "Company B reported total assets of $27,275,300.",
        },
        expected={"E1": "uncertain"},
    ),

    # --------------------------------------------------------
    # Reporting periods and qualifiers
    # --------------------------------------------------------

    CitationCase(
        name="missing_reporting_year",
        claim="Total assets in 1997 were $27,275,300.",
        evidence={
            "E1": "Total assets were $27,275,300.",
        },
        expected={"E1": "uncertain"},
    ),

    CitationCase(
        name="wrong_liabilities_value",
        claim="Total liabilities in 1997 were $25,000,000.",
        evidence={
            "E1": "Total liabilities in 1997 were $24,664,500.",
        },
        expected={"E1": "contradictory"},
    ),

    CitationCase(
        name="beginning_retained_earnings_exact",
        claim="Beginning retained earnings were $1,900,300.",
        evidence={
            "E1": "Retained earnings at the beginning of the year were $1,900,300.",
        },
        expected={"E1": "relevant"},
    ),

    CitationCase(
        name="ending_retained_earnings_exact",
        claim="Ending retained earnings were $2,610,800.",
        evidence={
            "E1": "Retained earnings at the end of the year were $2,610,800.",
        },
        expected={"E1": "relevant"},
    ),

    CitationCase(
        name="different_year_same_metric",
        claim="Total liabilities in 1997 were $24,664,500.",
        evidence={
            "E1": "Total liabilities in 1996 were $24,664,500.",
        },
        expected={"E1": "uncertain"},
    ),

    # --------------------------------------------------------
    # Calculations and trends
    # --------------------------------------------------------

    CitationCase(
        name="growth_calculation_support",
        claim="Total assets increased by $5 million between 1996 and 1997.",
        evidence={
            "E1": "Total assets in 1996 were $22 million and in 1997 were $27 million.",
        },
        expected={"E1": "relevant"},
    ),

    CitationCase(
        name="unsupported_growth_percentage",
        claim="Total assets increased by 25% between 1996 and 1997.",
        evidence={
            "E1": "Total assets in 1996 were $22 million and in 1997 were $27 million.",
        },
        expected={"E1": "relevant"},
    ),

    CitationCase(
        name="unrelated_evidence_for_calculation",
        claim="Net income increased by 10% in 1997.",
        evidence={
            "E1": "Total assets in 1996 were $22 million and in 1997 were $27 million.",
        },
        expected={"E1": "irrelevant"},
    ),

    # --------------------------------------------------------
    # Context and source distinctions
    # --------------------------------------------------------

    CitationCase(
        name="same_metric_different_statement",
        claim="Net income in 1997 was $5 million.",
        evidence={
            "E1": "Retained earnings in the balance sheet were $5 million.",
        },
        expected={"E1": "irrelevant"},
    ),

    CitationCase(
        name="balance_sheet_value_support",
        claim="Total liabilities in the balance sheet were $24,664,500.",
        evidence={
            "E1": "The balance sheet reports total liabilities of $24,664,500.",
        },
        expected={"E1": "relevant"},
    ),

    CitationCase(
        name="related_metric_missing_context",
        claim="Cash equivalents in 1997 were $2 million.",
        evidence={
            "E1": "Cash and cash equivalents were $2 million.",
        },
        expected={"E1": "uncertain"},
    ),
]


# ============================================================
# MULTI-CLAIM BENCHMARK
# ============================================================

MULTI_CLAIM_CASES = [
    # Original cases
    MultiClaimCase(
        name="multiple_claims_mixed_quality",
        claims=[
            "Total assets in 1997 were $27,275,300.",
            "Total liabilities in 1997 were $24,664,500.",
        ],
        evidence={
            "E1": "Total assets in 1997 were $27,275,300.",
            "E2": "Total liabilities in 1997 were $24,664,500.",
            "E3": "The organization employed 250 workers.",
        },
        citations=[
            ["E1", "E3"],
            ["E2"],
        ],
        expected={
            (0, "E1"): "relevant",
            (0, "E3"): "irrelevant",
            (1, "E2"): "relevant",
        },
    ),

    MultiClaimCase(
        name="shared_evidence_across_claims",
        claims=[
            "Total assets in 1997 were $27,275,300.",
            "Total assets in 1997 were greater than $20 million.",
        ],
        evidence={
            "E1": "Total assets in 1997 were $27,275,300.",
        },
        citations=[
            ["E1"],
            ["E1"],
        ],
        expected={
            (0, "E1"): "relevant",
            (1, "E1"): "relevant",
        },
    ),

    # New multi-claim cases
    MultiClaimCase(
        name="compound_financial_claims",
        claims=[
            "Total assets in 1997 were $27,275,300 and total liabilities were $24,664,500.",
            "Total revenue in 1997 was $10 million.",
        ],
        evidence={
            "E1": "Total assets in 1997 were $27,275,300.",
            "E2": "Total liabilities in 1997 were $24,664,500.",
            "E3": "Total revenue in 1997 was $10 million.",
            "E4": "The organization employed 250 workers.",
        },
        citations=[
            ["E1", "E2"],
            ["E3", "E4"],
        ],
        expected={
            (0, "E1"): "relevant",
            (0, "E2"): "relevant",
            (1, "E3"): "relevant",
            (1, "E4"): "irrelevant",
        },
    ),

    MultiClaimCase(
        name="shared_and_irrelevant_evidence",
        claims=[
            "Total assets in 1997 were $27,275,300.",
            "Total assets in 1997 exceeded $20 million.",
        ],
        evidence={
            "E1": "Total assets in 1997 were $27,275,300.",
            "E2": "Total liabilities in 1997 were $24,664,500.",
            "E3": "Total revenue in 1997 was $10 million.",
        },
        citations=[
            ["E1", "E2"],
            ["E1", "E3"],
        ],
        expected={
            (0, "E1"): "relevant",
            (0, "E2"): "irrelevant",
            (1, "E1"): "relevant",
            (1, "E3"): "irrelevant",
        },
    ),

    MultiClaimCase(
        name="financial_qualifier_and_period_context",
        claims=[
            "Total assets in 1997 were $27,275,300.",
            "Beginning retained earnings were $1,900,300.",
        ],
        evidence={
            "E1": "Total assets were $27,275,300.",
            "E2": "The financial statement covers the year 1997.",
            "E3": "Retained earnings were $1,900,300.",
            "E4": "Ending retained earnings were $2,610,800.",
        },
        citations=[
            ["E1", "E2"],
            ["E3", "E4"],
        ],
        expected={
            (0, "E1"): "relevant",
            (0, "E2"): "relevant",
            (1, "E3"): "uncertain",
            (1, "E4"): "uncertain",
        },
    ),
]


# ============================================================
# FIXTURE BUILDERS
# ============================================================

def build_source(evidence_id: str) -> EvidenceSource:
    return EvidenceSource(
        chunk_id=f"chunk-{evidence_id}",
        document_id="citation-evaluation-document",
        page_numbers=[1],
        table_index=0,
        table_label="Financial Statement",
        row_index=1,
        chunk_type="table_row",
        section="FINANCIALS",
        parent_label=None,
        retrieval_score=0.95,
        needs_review=False,
    )


def build_context(
    question: str,
    evidence: dict[str, str],
) -> EvidenceContext:
    return EvidenceContext(
        question=question,
        evidence=[
            EvidenceItem(
                evidence_id=evidence_id,
                content=content,
                source=build_source(evidence_id),
            )
            for evidence_id, content in evidence.items()
        ],
    )


def build_answer(
    claim: str,
    citations: list[str],
) -> GeneratedAnswer:
    return GeneratedAnswer(
        claims=[
            AnswerClaim(
                text=claim,
                citations=citations,
            )
        ],
        insufficient_evidence=False,
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(results: list[dict]) -> dict:
    confusion = {
        label: Counter()
        for label in LABELS
    }

    correct = 0
    total = 0

    for result in results:
        expected = result["expected"]
        actual = result["actual"]

        if expected not in LABELS or actual not in LABELS:
            raise ValueError(
                f"Invalid benchmark label: {expected=} {actual=}"
            )

        total += 1

        if expected == actual:
            correct += 1

        confusion[expected][actual] += 1

    per_class = {}

    for label in LABELS:
        tp = confusion[label][label]

        fp = sum(
            confusion[other][label]
            for other in LABELS
            if other != label
        )

        fn = sum(
            confusion[label][other]
            for other in LABELS
            if other != label
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[label].values()),
        }

    irrelevant_cases = [
        item for item in results
        if item["expected"] == "irrelevant"
    ]

    contradiction_cases = [
        item for item in results
        if item["expected"] == "contradictory"
    ]

    false_relevance = sum(
        item["actual"] == "relevant"
        for item in irrelevant_cases
    )

    false_relevance_on_contradiction = sum(
        item["actual"] == "relevant"
        for item in contradiction_cases
    )

    return {
        "total_assessments": total,
        "correct_assessments": correct,
        "incorrect_assessments": total - correct,
        "accuracy": correct / total if total else 0.0,
        "per_class": per_class,
        "irrelevant_false_acceptance_rate": (
            false_relevance / len(irrelevant_cases)
            if irrelevant_cases else 0.0
        ),
        "contradiction_false_acceptance_rate": (
            false_relevance_on_contradiction
            / len(contradiction_cases)
            if contradiction_cases else 0.0
        ),
        "confusion_matrix": {
            label: dict(confusion[label])
            for label in LABELS
        },
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_single_claim_cases(evaluator):
    results = []

    for case in CASES:
        print(f"\nCASE: {case.name}")
        print("-" * 70)

        citations = list(case.evidence.keys())

        answer = build_answer(
            claim=case.claim,
            citations=citations,
        )

        context = build_context(
            question=case.claim,
            evidence=case.evidence,
        )

        report = evaluator.evaluate(answer, context)

        actual_by_id = {
            item.citation_id: item
            for item in report.assessments
        }

        if set(actual_by_id) != set(case.expected):
            raise ValueError(
                f"Unexpected assessment coverage in {case.name}"
            )

        for citation_id, expected in case.expected.items():
            actual_item = actual_by_id[citation_id]
            actual = actual_item.verdict

            passed = actual == expected

            print(
                f"{citation_id}: expected={expected:<13} "
                f"actual={actual:<13} "
                f"{'PASS' if passed else 'FAIL'}"
            )

            if not passed:
                print(
                    "  Explanation:",
                    actual_item.explanation,
                )

            results.append({
                "case": case.name,
                "claim_index": 0,
                "citation_id": citation_id,
                "expected": expected,
                "actual": actual,
                "explanation": actual_item.explanation,
            })

    return results


def evaluate_multi_claim_cases(evaluator):
    results = []

    for case in MULTI_CLAIM_CASES:
        print(f"\nMULTI-CLAIM CASE: {case.name}")
        print("-" * 70)

        if len(case.claims) != len(case.citations):
            raise ValueError(
                f"Claim/citation count mismatch in {case.name}"
            )

        answer = GeneratedAnswer(
            claims=[
                AnswerClaim(
                    text=claim,
                    citations=citations,
                )
                for claim, citations in zip(
                    case.claims,
                    case.citations,
                )
            ],
            insufficient_evidence=False,
        )

        context = build_context(
            question="Evaluate the financial claims.",
            evidence=case.evidence,
        )

        report = evaluator.evaluate(answer, context)

        actual_by_pair = {
            (item.claim_index, item.citation_id): item
            for item in report.assessments
        }

        if set(actual_by_pair) != set(case.expected):
            raise ValueError(
                f"Unexpected assessment coverage in {case.name}"
            )

        for pair, expected in case.expected.items():
            actual_item = actual_by_pair[pair]
            actual = actual_item.verdict

            passed = actual == expected

            print(
                f"Claim {pair[0]} / {pair[1]}: "
                f"expected={expected:<13} "
                f"actual={actual:<13} "
                f"{'PASS' if passed else 'FAIL'}"
            )

            if not passed:
                print(
                    "  Explanation:",
                    actual_item.explanation,
                )

            results.append({
                "case": case.name,
                "claim_index": pair[0],
                "citation_id": pair[1],
                "expected": expected,
                "actual": actual,
                "explanation": actual_item.explanation,
            })

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 75)
    print("FINSIGHT - EXPANDED CITATION QUALITY EVALUATION")
    print("=" * 75)

    expected_assessments = (
        sum(len(case.expected) for case in CASES)
        + sum(len(case.expected) for case in MULTI_CLAIM_CASES)
    )

    print(f"Single-claim cases: {len(CASES)}")
    print(f"Multi-claim cases:  {len(MULTI_CLAIM_CASES)}")
    print(f"Expected assessments: {expected_assessments}")

    evaluator = CitationQualityEvaluator()

    results = []

    results.extend(
        evaluate_single_claim_cases(evaluator)
    )

    results.extend(
        evaluate_multi_claim_cases(evaluator)
    )

    metrics = calculate_metrics(results)

    print("\n")
    print("=" * 75)
    print("CITATION QUALITY EVALUATION RESULTS")
    print("=" * 75)

    print(
        f"Total assessments: "
        f"{metrics['total_assessments']}"
    )

    print(
        f"Correct assessments: "
        f"{metrics['correct_assessments']}"
    )

    print(
        f"Incorrect assessments: "
        f"{metrics['incorrect_assessments']}"
    )

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Irrelevant false acceptance rate: "
        f"{metrics['irrelevant_false_acceptance_rate'] * 100:.2f}%"
    )

    print(
        f"Contradiction false acceptance rate: "
        f"{metrics['contradiction_false_acceptance_rate'] * 100:.2f}%"
    )

    print("\nPER-CLASS METRICS")

    for label, values in metrics["per_class"].items():
        print(
            f"{label:<14} "
            f"Precision: {values['precision'] * 100:6.2f}% | "
            f"Recall: {values['recall'] * 100:6.2f}% | "
            f"F1: {values['f1'] * 100:6.2f}% | "
            f"Support: {values['support']}"
        )

    print("\nCONFUSION MATRIX")

    for expected, predictions in metrics["confusion_matrix"].items():
        print(f"{expected}: {predictions}")

    output = {
        "metrics": metrics,
        "results": results,
    }

    output_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "evaluation"
        / "citation_quality_results.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
