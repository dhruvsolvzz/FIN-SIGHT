
import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from app.schemas.answer import AnswerClaim, GeneratedAnswer
from app.schemas.faithfulness import FaithfulnessReport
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
    question: str
    claim: str
    evidence: str
    expected: str


CASES = [
    BenchmarkCase(
        name="Exact total assets",
        question="What were total assets in 1997?",
        claim="Total assets in 1997 were $27,275,300.",
        evidence="For the year ended December 31, 1997, Total Assets were $27,275,300.",
        expected="supported",
    ),
    BenchmarkCase(
        name="Beginning retained earnings",
        question="What were beginning retained earnings?",
        claim="Beginning retained earnings were $1,900,300.",
        evidence="RETAINED EARNINGS — Beginning of Year: $1,900,300.",
        expected="supported",
    ),
    BenchmarkCase(
        name="Incorrect total assets",
        question="What were total assets in 1997?",
        claim="Total assets in 1997 were $30,000,000.",
        evidence="For the year ended December 31, 1997, Total Assets were $27,275,300.",
        expected="unsupported",
    ),
    BenchmarkCase(
        name="Incorrect total liabilities",
        question="What were total liabilities in 1997?",
        claim="Total liabilities in 1997 were $25,000,000.",
        evidence="For the year ended December 31, 1997, Total Liabilities were $24,664,500.",
        expected="unsupported",
    ),
    BenchmarkCase(
        name="Missing reporting period",
        question="What were total assets in 1997?",
        claim="Total assets in 1997 were $27,275,300.",
        evidence="Total Assets were reported as $27,275,300. The reporting period is not identified in this excerpt.",
        expected="uncertain",
    ),
    BenchmarkCase(
        name="Ambiguous retained earnings qualifier",
        question="What were beginning retained earnings?",
        claim="Beginning retained earnings were $2,610,800.",
        evidence="Balance Sheet, EQUITY section: Retained Earnings $2,610,800. The excerpt does not identify this as the beginning-of-year balance.",
        expected="uncertain",
    ),
]


LABELS = ("supported", "unsupported", "uncertain")


def build_context(case: BenchmarkCase) -> EvidenceContext:
    """Create a fixed evidence context without running retrieval."""

    source = EvidenceSource(
        chunk_id=str(uuid4()),
        document_id=str(uuid4()),
        page_numbers=[1],
        table_index=1,
        row_index=1,
        section="BENCHMARK",
        parent_label=None,
        retrieval_score=1.0,
        needs_review=False,
        table_label="Faithfulness benchmark evidence",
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
    """Create a fixed claim without running answer generation."""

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
    """Calculate multiclass metrics from completed benchmark cases."""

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

    # Dangerous failure: unsupported or uncertain claims accepted as supported.
    non_supported_total = sum(
        sum(confusion[label].values())
        for label in ("unsupported", "uncertain")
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

    metrics["confusion_matrix"] = confusion

    return metrics


def main():
    print("\nFINSIGHT - FAITHFULNESS VERIFIER BENCHMARK")
    print("=" * 65)

    verifier = FaithfulnessVerifier()
    results = []

    for index, case in enumerate(CASES, start=1):
        print(f"\nCASE {index}: {case.name}")
        print(f"Claim:    {case.claim}")
        print(f"Expected: {case.expected}")

        try:
            context = build_context(case)
            answer = build_answer(case)

            report: FaithfulnessReport = verifier.verify(
                answer=answer,
                context=context,
            )

            actual = report.verifications[0].verdict
            explanation = report.verifications[0].explanation

            passed = actual == case.expected

            results.append({
                "name": case.name,
                "expected": case.expected,
                "actual": actual,
                "passed": passed,
                "explanation": explanation,
            })

            print(f"Actual:   {actual}")
            print(f"Result:   {'PASS' if passed else 'FAIL'}")
            print(f"Reason:   {explanation}")

        except Exception as exc:
            print(f"ERROR: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 65)
    print("BENCHMARK SUMMARY")
    print("=" * 65)

    if not results:
        print("No cases completed. Check the error messages above.")
        return

    completed = len(results)
    passed = sum(result["passed"] for result in results)

    print(f"Completed cases: {completed}/{len(CASES)}")
    print(f"Correct verdicts: {passed}/{completed}")
    print(f"Case accuracy: {passed / completed:.2%}")

    metrics = calculate_metrics(results)

    print(f"\nOverall accuracy: {metrics['accuracy']:.2%}")
    print(f"False acceptance rate: {metrics['false_acceptance_rate']:.2%}")
    print(f"False rejection rate: {metrics['false_rejection_rate']:.2%}")

    print("\nPer-class metrics:")
    for label, values in metrics["per_class"].items():
        print(
            f"{label:12} "
            f"Precision: {values['precision']:.2%} | "
            f"Recall: {values['recall']:.2%} | "
            f"F1: {values['f1']:.2%}"
        )

    print("\nConfusion matrix (expected rows, actual columns):")
    print(f"{'':15} {'supported':>12} {'unsupported':>12} {'uncertain':>12}")

    for expected in LABELS:
        row = metrics["confusion_matrix"][expected]
        print(
            f"{expected:15} "
            f"{row['supported']:>12} "
            f"{row['unsupported']:>12} "
            f"{row['uncertain']:>12}"
        )

    output_path = Path("data/evaluation/faithfulness_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "completed_cases": completed,
        "total_cases": len(CASES),
        "results": results,
        "metrics": metrics,
    }

    output_path.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8",
    )

    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
