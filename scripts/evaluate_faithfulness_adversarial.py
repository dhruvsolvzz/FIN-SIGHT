
import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from app.schemas.answer import AnswerClaim, GeneratedAnswer
from app.services.context_builder import (
    EvidenceContext,
    EvidenceItem,
    EvidenceSource,
)
from app.services.faithfulness_verifier import FaithfulnessVerifier


load_dotenv()


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    category: str
    question: str
    claim: str
    evidence: str
    expected: str


CASES = [
    # =========================================================
    # SUPPORTED: 7 cases
    # =========================================================
    BenchmarkCase(
        name="Exact asset value",
        category="numeric_precision",
        question="What were total assets in 1997?",
        claim="Total assets in 1997 were $27,275,300.",
        evidence="For the year ended December 31, 1997, Total Assets were $27,275,300.",
        expected="supported",
    ),
    BenchmarkCase(
        name="Equivalent million notation",
        category="numeric_precision",
        question="What were total assets in 1997?",
        claim="Total assets in 1997 were approximately $27.2753 million.",
        evidence="For 1997, Total Assets were $27,275,300.",
        expected="supported",
    ),
    BenchmarkCase(
        name="Exact liability value",
        category="numeric_precision",
        question="What were total liabilities in 1997?",
        claim="Total liabilities in 1997 were $24,664,500.",
        evidence="For 1997, Total Liabilities were $24,664,500.",
        expected="supported",
    ),
    BenchmarkCase(
        name="Beginning retained earnings",
        category="financial_qualifier",
        question="What were beginning retained earnings?",
        claim="Beginning retained earnings were $1,900,300.",
        evidence="RETAINED EARNINGS — Beginning of Year: $1,900,300.",
        expected="supported",
    ),
    BenchmarkCase(
        name="Thousands unit conversion",
        category="unit_conversion",
        question="What were total assets?",
        claim="Total assets were $27,275,300.",
        evidence="Total Assets: 27,275.3 (dollars in thousands).",
        expected="supported",
    ),
    BenchmarkCase(
        name="Explicit negative amount",
        category="sign_handling",
        question="What was the reported net loss?",
        claim="The reported net loss was negative $500,000.",
        evidence="The statement reports a net loss of ($500,000).",
        expected="supported",
    ),
    BenchmarkCase(
        name="Explicit decrease",
        category="trend_and_negation",
        question="How did liabilities change?",
        claim="Total liabilities decreased from $25,000,000 to $24,664,500.",
        evidence="Total liabilities were $25,000,000 in 1996 and $24,664,500 in 1997, a decrease.",
        expected="supported",
    ),

    # =========================================================
    # UNSUPPORTED: 7 cases
    # Direct contradictory evidence exists.
    # =========================================================
    BenchmarkCase(
        name="Incorrect asset value",
        category="numeric_contradiction",
        question="What were total assets in 1997?",
        claim="Total assets in 1997 were $30,000,000.",
        evidence="For 1997, Total Assets were $27,275,300.",
        expected="unsupported",
    ),
    BenchmarkCase(
        name="Incorrect liability value",
        category="numeric_contradiction",
        question="What were total liabilities in 1997?",
        claim="Total liabilities in 1997 were $25,000,000.",
        evidence="For 1997, Total Liabilities were $24,664,500.",
        expected="unsupported",
    ),
    BenchmarkCase(
        name="Incorrect retained earnings",
        category="financial_qualifier",
        question="What were beginning retained earnings?",
        claim="Beginning retained earnings were $2,610,800.",
        evidence="Beginning-of-year retained earnings were $1,900,300.",
        expected="unsupported",
    ),
    BenchmarkCase(
        name="Wrong sign",
        category="sign_handling",
        question="What was the reported net loss?",
        claim="The company reported positive net income of $500,000.",
        evidence="The statement reports a net loss of ($500,000).",
        expected="unsupported",
    ),
    BenchmarkCase(
        name="Reversed financial trend",
        category="trend_and_negation",
        question="How did liabilities change?",
        claim="Total liabilities increased from $25,000,000 to $24,664,500.",
        evidence="Total liabilities were $25,000,000 in 1996 and $24,664,500 in 1997, a decrease.",
        expected="unsupported",
    ),
    BenchmarkCase(
        name="Incorrect unit scale",
        category="unit_conversion",
        question="What were total assets?",
        claim="Total assets were only $27,275.3.",
        evidence="Total Assets: 27,275.3 (dollars in thousands).",
        expected="unsupported",
    ),
    BenchmarkCase(
        name="Contradicted negation",
        category="negation",
        question="Were liabilities reported?",
        claim="The document explicitly states that no liabilities were reported.",
        evidence="The Balance Sheet reports Total Liabilities of $24,664,500.",
        expected="unsupported",
    ),

    # =========================================================
    # UNCERTAIN: 6 cases
    # Evidence is insufficient to establish or contradict.
    # =========================================================
    BenchmarkCase(
        name="Missing reporting year",
        category="missing_context",
        question="What were total assets in 1997?",
        claim="Total assets in 1997 were $27,275,300.",
        evidence="Total Assets were reported as $27,275,300. The reporting year is not identified in this excerpt.",
        expected="uncertain",
    ),
    BenchmarkCase(
        name="Unverified reporting year",
        category="date_qualification",
        question="What were total assets in 1998?",
        claim="Total assets in 1998 were $27,275,300.",
        evidence="For the year ended December 31, 1997, Total Assets were $27,275,300.",
        expected="uncertain",
    ),
    BenchmarkCase(
        name="Ambiguous retained earnings",
        category="financial_qualifier",
        question="What were beginning retained earnings?",
        claim="Beginning retained earnings were $2,610,800.",
        evidence="Balance Sheet, EQUITY section: Retained Earnings $2,610,800. The excerpt does not identify this as the beginning-of-year balance.",
        expected="uncertain",
    ),
    BenchmarkCase(
        name="Unsupported derived calculation",
        category="calculation",
        question="What was the company's net income?",
        claim="The company's net income was $2,610,800.",
        evidence="The document reports Total Assets of $27,275,300 and Total Liabilities of $24,664,500.",
        expected="uncertain",
    ),
    BenchmarkCase(
        name="Partially supported compound claim",
        category="partial_support",
        question="What were assets and revenue?",
        claim="Total assets were $27,275,300 and total revenue was $10,000,000.",
        evidence="For 1997, Total Assets were $27,275,300. This excerpt does not report total revenue.",
        expected="uncertain",
    ),
    BenchmarkCase(
        name="Wrong evidence for the claim",
        category="citation_mismatch",
        question="What were total assets in 1997?",
        claim="Total assets in 1997 were $27,275,300.",
        evidence="For 1997, Total Liabilities were $24,664,500.",
        expected="uncertain",
    ),
]


LABELS = ("supported", "unsupported", "uncertain")


def build_context(case: BenchmarkCase) -> EvidenceContext:
    source = EvidenceSource(
        chunk_id=str(uuid4()),
        document_id=str(uuid4()),
        page_numbers=[1],
        table_index=1,
        row_index=1,
        section="ADVERSARIAL_BENCHMARK",
        parent_label=None,
        retrieval_score=1.0,
        needs_review=False,
        table_label="Adversarial benchmark evidence",
        chunk_type="table_row",
    )

    evidence = EvidenceItem(
        evidence_id="E1",
        content=case.evidence,
        source=source,
    )

    return EvidenceContext(
        question=case.question,
        evidence=[evidence],
    )


def build_answer(case: BenchmarkCase) -> GeneratedAnswer:
    return GeneratedAnswer(
        claims=[
            AnswerClaim(
                text=case.claim,
                citations=["E1"],
            )
        ],
        insufficient_evidence=False,
    )


def calculate_metrics(results: list[dict]) -> dict:
    confusion = {
        expected: {actual: 0 for actual in LABELS}
        for expected in LABELS
    }

    for result in results:
        confusion[result["expected"]][result["actual"]] += 1

    total = len(results)
    correct = sum(
        confusion[label][label]
        for label in LABELS
    )

    metrics = {
        "accuracy": correct / total if total else 0.0,
        "per_class": {},
    }

    for label in LABELS:
        true_positive = confusion[label][label]

        false_positive = sum(
            confusion[other][label]
            for other in LABELS
            if other != label
        )

        false_negative = sum(
            confusion[label][other]
            for other in LABELS
            if other != label
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        metrics["per_class"][label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    # Unsupported or uncertain claims incorrectly accepted as supported.
    non_supported_total = (
        sum(confusion["unsupported"].values())
        + sum(confusion["uncertain"].values())
    )

    false_acceptances = (
        confusion["unsupported"]["supported"]
        + confusion["uncertain"]["supported"]
    )

    metrics["false_acceptance_rate"] = (
        false_acceptances / non_supported_total
        if non_supported_total
        else 0.0
    )

    # Supported claims incorrectly rejected or marked uncertain.
    supported_total = sum(confusion["supported"].values())

    false_rejections = (
        confusion["supported"]["unsupported"]
        + confusion["supported"]["uncertain"]
    )

    metrics["false_rejection_rate"] = (
        false_rejections / supported_total
        if supported_total
        else 0.0
    )

    # Uncertain claims incorrectly classified as unsupported.
    uncertain_total = sum(confusion["uncertain"].values())

    metrics["over_rejection_rate"] = (
        confusion["uncertain"]["unsupported"] / uncertain_total
        if uncertain_total
        else 0.0
    )

    # Unsupported claims incorrectly classified as uncertain.
    unsupported_total = sum(confusion["unsupported"].values())

    metrics["over_abstention_rate"] = (
        confusion["unsupported"]["uncertain"] / unsupported_total
        if unsupported_total
        else 0.0
    )

    metrics["confusion_matrix"] = confusion

    return metrics


def main():
    print("\nFINSIGHT - ADVERSARIAL FAITHFULNESS BENCHMARK")
    print("=" * 75)

    verifier = FaithfulnessVerifier()

    results = []
    failures = []

    for index, case in enumerate(CASES, start=1):
        print(f"\nCASE {index}/{len(CASES)}: {case.name}")
        print(f"Category: {case.category}")
        print(f"Expected: {case.expected}")
        print(f"Claim:    {case.claim}")

        try:
            report = verifier.verify(
                answer=build_answer(case),
                context=build_context(case),
            )

            if len(report.verifications) != 1:
                raise ValueError(
                    "Expected exactly one verification for this case."
                )

            verification = report.verifications[0]
            actual = verification.verdict
            passed = actual == case.expected

            result = {
                "name": case.name,
                "category": case.category,
                "expected": case.expected,
                "actual": actual,
                "passed": passed,
                "explanation": verification.explanation,
            }

            results.append(result)

            if not passed:
                failures.append(result)

            print(f"Actual:   {actual}")
            print(f"Result:   {'PASS' if passed else 'FAIL'}")
            print(f"Reason:   {verification.explanation}")

        except Exception as exc:
            error_result = {
                "name": case.name,
                "category": case.category,
                "expected": case.expected,
                "error": f"{type(exc).__name__}: {exc}",
            }

            failures.append(error_result)
            print(f"ERROR: {error_result['error']}")

    print("\n" + "=" * 75)
    print("BENCHMARK SUMMARY")
    print("=" * 75)

    completed = len(results)
    passed = sum(result["passed"] for result in results)

    print(f"Total cases:       {len(CASES)}")
    print(f"Completed:         {completed}")
    print(f"Correct verdicts:  {passed}")
    print(f"Failed/errors:     {len(failures)}")

    if results:
        metrics = calculate_metrics(results)

        print(f"\nAccuracy:                {metrics['accuracy']:.2%}")
        print(
            "False acceptance rate:  "
            f"{metrics['false_acceptance_rate']:.2%}"
        )
        print(
            "False rejection rate:   "
            f"{metrics['false_rejection_rate']:.2%}"
        )
        print(
            "Over-rejection rate:    "
            f"{metrics['over_rejection_rate']:.2%}"
        )
        print(
            "Over-abstention rate:   "
            f"{metrics['over_abstention_rate']:.2%}"
        )

        print("\nPer-class metrics:")

        for label, values in metrics["per_class"].items():
            print(
                f"{label:12} "
                f"Precision: {values['precision']:.2%} | "
                f"Recall: {values['recall']:.2%} | "
                f"F1: {values['f1']:.2%}"
            )

        print("\nConfusion matrix:")
        print(
            f"{'Expected':15} "
            f"{'supported':>12} "
            f"{'unsupported':>12} "
            f"{'uncertain':>12}"
        )

        for expected in LABELS:
            row = metrics["confusion_matrix"][expected]

            print(
                f"{expected:15} "
                f"{row['supported']:>12} "
                f"{row['unsupported']:>12} "
                f"{row['uncertain']:>12}"
            )

    else:
        metrics = None
        print("\nNo cases completed successfully.")

    if failures:
        print("\nFAILED CASES:")

        for failure in failures:
            actual = failure.get(
                "actual",
                failure.get("error", "Unknown error"),
            )
            print(f"- {failure['name']}: {actual}")

    output = {
        "total_cases": len(CASES),
        "completed_cases": completed,
        "correct_verdicts": passed,
        "failures": failures,
        "results": results,
        "metrics": metrics,
    }

    output_path = Path(
        "data/evaluation/faithfulness_adversarial_results.json"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8",
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
