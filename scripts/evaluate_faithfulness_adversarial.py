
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


LABELS = ("supported", "unsupported", "uncertain")


# =============================================================
# BENCHMARK DATA MODELS
# =============================================================

@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    category: str
    question: str
    claim: str
    evidence: str
    expected: str


@dataclass(frozen=True)
class MultiClaimCase:
    name: str
    question: str
    claims: tuple[str, ...]
    evidences: tuple[tuple[str, str], ...]
    citations: tuple[tuple[str, ...], ...]
    expected_verdicts: tuple[str, ...] = ()
    expected_error: bool = False


# =============================================================
# ORIGINAL SINGLE-CLAIM BENCHMARK: 20 CASES
# =============================================================

CASES = [
    # SUPPORTED: 7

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

    # UNSUPPORTED: 7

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

    # UNCERTAIN: 6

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


# =============================================================
# MULTI-CLAIM BENCHMARK: 8 CASES
# =============================================================

MULTI_CLAIM_CASES = [
    MultiClaimCase(
        name="Two supported claims with separate citations",
        question="What were assets and liabilities in 1997?",
        claims=(
            "Total assets in 1997 were $27,275,300.",
            "Total liabilities in 1997 were $24,664,500.",
        ),
        evidences=(
            ("E1", "For 1997, Total Assets were $27,275,300."),
            ("E2", "For 1997, Total Liabilities were $24,664,500."),
        ),
        citations=(("E1",), ("E2",)),
        expected_verdicts=("supported", "supported"),
    ),

    MultiClaimCase(
        name="Two claims sharing one evidence source",
        question="What were assets and liabilities?",
        claims=(
            "Total assets were $27,275,300.",
            "Total liabilities were $24,664,500.",
        ),
        evidences=(
            (
                "E1",
                "The Balance Sheet reports Total Assets of $27,275,300 "
                "and Total Liabilities of $24,664,500.",
            ),
        ),
        citations=(("E1",), ("E1",)),
        expected_verdicts=("supported", "supported"),
    ),

    MultiClaimCase(
        name="One supported and one contradicted claim",
        question="What were assets and liabilities?",
        claims=(
            "Total assets were $27,275,300.",
            "Total liabilities were $30,000,000.",
        ),
        evidences=(
            ("E1", "Total Assets were $27,275,300."),
            ("E2", "Total Liabilities were $24,664,500."),
        ),
        citations=(("E1",), ("E2",)),
        expected_verdicts=("supported", "unsupported"),
    ),

    MultiClaimCase(
        name="One supported and one uncertain claim",
        question="What were assets and revenue?",
        claims=(
            "Total assets were $27,275,300.",
            "Total revenue was $10,000,000.",
        ),
        evidences=(
            ("E1", "Total Assets were $27,275,300."),
            ("E2", "The excerpt does not provide revenue information."),
        ),
        citations=(("E1",), ("E2",)),
        expected_verdicts=("supported", "uncertain"),
    ),

    MultiClaimCase(
        name="Unrelated evidence cited for a claim",
        question="What were total assets?",
        claims=(
            "Total assets were $27,275,300.",
        ),
        evidences=(
            ("E1", "Total Liabilities were $24,664,500."),
        ),
        citations=(("E1",),),
        expected_verdicts=("uncertain",),
    ),

    MultiClaimCase(
        name="One claim supported by multiple evidence sources",
        question="What were total assets in 1997?",
        claims=(
            "Total assets in 1997 were $27,275,300.",
        ),
        evidences=(
            ("E1", "Total Assets were $27,275,300."),
            ("E2", "The reporting period ended December 31, 1997."),
        ),
        citations=(("E1", "E2"),),
        expected_verdicts=("supported",),
    ),

    MultiClaimCase(
        name="Three claims with mixed verdicts",
        question="Summarize the reported financial position.",
        claims=(
            "Total assets were $27,275,300.",
            "Total liabilities were $24,664,500.",
            "Net income was $5,000,000.",
        ),
        evidences=(
            ("E1", "Total Assets were $27,275,300."),
            ("E2", "Total Liabilities were $24,664,500."),
        ),
        citations=(("E1",), ("E2",), ("E1", "E2")),
        expected_verdicts=("supported", "supported", "uncertain"),
    ),

    MultiClaimCase(
        name="Unknown citation ID",
        question="What were total assets?",
        claims=(
            "Total assets were $27,275,300.",
        ),
        evidences=(
            ("E1", "Total Assets were $27,275,300."),
        ),
        citations=(("E99",),),
        expected_error=True,
    ),
]


# =============================================================
# CONTEXT AND ANSWER BUILDERS
# =============================================================

def build_source(section: str) -> EvidenceSource:
    return EvidenceSource(
        chunk_id=str(uuid4()),
        document_id=str(uuid4()),
        page_numbers=[1],
        table_index=1,
        row_index=1,
        section=section,
        parent_label=None,
        retrieval_score=1.0,
        needs_review=False,
        table_label="Adversarial benchmark evidence",
        chunk_type="table_row",
    )


def build_context(case: BenchmarkCase) -> EvidenceContext:
    evidence = EvidenceItem(
        evidence_id="E1",
        content=case.evidence,
        source=build_source("ADVERSARIAL_BENCHMARK"),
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


def build_multi_claim_context(case: MultiClaimCase) -> EvidenceContext:
    evidence_items = []

    for evidence_id, content in case.evidences:
        evidence_items.append(
            EvidenceItem(
                evidence_id=evidence_id,
                content=content,
                source=build_source("MULTI_CLAIM_BENCHMARK"),
            )
        )

    return EvidenceContext(
        question=case.question,
        evidence=evidence_items,
    )


def build_multi_claim_answer(case: MultiClaimCase) -> GeneratedAnswer:
    if len(case.claims) != len(case.citations):
        raise ValueError("Every claim must have a corresponding citation list.")

    if not case.expected_error and len(case.claims) != len(case.expected_verdicts):
        raise ValueError(
            "Every claim must have a corresponding expected verdict."
        )

    return GeneratedAnswer(
        claims=[
            AnswerClaim(
                text=claim,
                citations=list(citations),
            )
            for claim, citations in zip(case.claims, case.citations)
        ],
        insufficient_evidence=False,
    )


# =============================================================
# METRICS
# =============================================================

def calculate_metrics(results: list[dict]) -> dict:
    confusion = {
        expected: {actual: 0 for actual in LABELS}
        for expected in LABELS
    }

    for result in results:
        if result.get("actual") not in LABELS:
            continue

        expected = result["expected"]
        actual = result["actual"]

        if expected in LABELS:
            confusion[expected][actual] += 1

    total = sum(
        sum(row.values())
        for row in confusion.values()
    )

    correct = sum(
        confusion[label][label]
        for label in LABELS
    )

    metrics = {
        "evaluated_claims": total,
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

    uncertain_total = sum(confusion["uncertain"].values())

    metrics["over_rejection_rate"] = (
        confusion["uncertain"]["unsupported"] / uncertain_total
        if uncertain_total
        else 0.0
    )

    unsupported_total = sum(confusion["unsupported"].values())

    metrics["over_abstention_rate"] = (
        confusion["unsupported"]["uncertain"] / unsupported_total
        if unsupported_total
        else 0.0
    )

    metrics["confusion_matrix"] = confusion

    return metrics


# =============================================================
# SINGLE-CLAIM EVALUATION
# =============================================================

def evaluate_single_claim_cases(verifier, results, failures):
    completed = 0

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
                    "Expected exactly one verification."
                )

            verification = report.verifications[0]

            if verification.claim_index != 0:
                raise ValueError(
                    "Unexpected claim index in verification report."
                )

            actual = verification.verdict
            passed = actual == case.expected

            result = {
                "type": "single_claim",
                "name": case.name,
                "category": case.category,
                "expected": case.expected,
                "actual": actual,
                "passed": passed,
                "explanation": verification.explanation,
            }

            results.append(result)
            completed += 1

            if not passed:
                failures.append(result)

            print(f"Actual:   {actual}")
            print(f"Result:   {'PASS' if passed else 'FAIL'}")
            print(f"Reason:   {verification.explanation}")

        except Exception as exc:
            error_result = {
                "type": "single_claim",
                "name": case.name,
                "category": case.category,
                "expected": case.expected,
                "error": f"{type(exc).__name__}: {exc}",
            }

            failures.append(error_result)
            print(f"ERROR: {error_result['error']}")

    return completed


# =============================================================
# MULTI-CLAIM EVALUATION
# =============================================================

def evaluate_multi_claim_cases(verifier, results, failures):
    completed_cases = 0

    print("\n" + "=" * 75)
    print("MULTI-CLAIM FAITHFULNESS EVALUATION")
    print("=" * 75)

    for case_number, case in enumerate(
        MULTI_CLAIM_CASES,
        start=1,
    ):
        print(
            f"\nMULTI-CLAIM CASE {case_number}/"
            f"{len(MULTI_CLAIM_CASES)}: {case.name}"
        )

        try:
            context = build_multi_claim_context(case)
            answer = build_multi_claim_answer(case)

            report = verifier.verify(
                answer=answer,
                context=context,
            )

            if case.expected_error:
                failure = {
                    "type": "multi_claim",
                    "name": case.name,
                    "error": (
                        "Expected verifier to reject unknown citation, "
                        "but verification succeeded."
                    ),
                }

                failures.append(failure)
                print("Result: FAIL")
                print(failure["error"])
                continue

            if len(report.verifications) != len(case.claims):
                raise ValueError(
                    f"Expected {len(case.claims)} verifications, "
                    f"received {len(report.verifications)}."
                )

            verification_by_index = {
                item.claim_index: item
                for item in report.verifications
            }

            if set(verification_by_index) != set(range(len(case.claims))):
                raise ValueError(
                    "Verification report contains missing or invalid "
                    "claim indices."
                )

            case_passed = True

            for index, claim in enumerate(case.claims):
                verification = verification_by_index[index]

                expected = case.expected_verdicts[index]
                actual = verification.verdict

                passed = actual == expected

                result = {
                    "type": "multi_claim",
                    "name": case.name,
                    "claim_index": index,
                    "claim": claim,
                    "citations": list(case.citations[index]),
                    "expected": expected,
                    "actual": actual,
                    "passed": passed,
                    "explanation": verification.explanation,
                }

                results.append(result)

                if not passed:
                    case_passed = False
                    failures.append(result)

                print(f"\nClaim {index + 1}: {claim}")
                print(f"Expected: {expected}")
                print(f"Actual:   {actual}")
                print(f"Result:   {'PASS' if passed else 'FAIL'}")
                print(f"Reason:   {verification.explanation}")

            completed_cases += 1

            print(
                f"\nCase result: "
                f"{'PASS' if case_passed else 'FAIL'}"
            )

        except Exception as exc:
            if case.expected_error and isinstance(exc, ValueError):
                completed_cases += 1

                result = {
                    "type": "multi_claim",
                    "name": case.name,
                    "expected": "citation_rejected",
                    "actual": "citation_rejected",
                    "passed": True,
                }

                results.append(result)

                print("Expected error: ValueError")
                print("Result: PASS")
                continue

            failure = {
                "type": "multi_claim",
                "name": case.name,
                "error": f"{type(exc).__name__}: {exc}",
            }

            failures.append(failure)
            print(f"Result: ERROR - {failure['error']}")

    return completed_cases


# =============================================================
# MAIN
# =============================================================

def main():
    print("\nFINSIGHT - ADVERSARIAL FAITHFULNESS BENCHMARK")
    print("=" * 75)

    verifier = FaithfulnessVerifier()

    results = []
    failures = []

    single_completed = evaluate_single_claim_cases(
        verifier=verifier,
        results=results,
        failures=failures,
    )

    multi_completed = evaluate_multi_claim_cases(
        verifier=verifier,
        results=results,
        failures=failures,
    )

    total_cases = len(CASES) + len(MULTI_CLAIM_CASES)
    completed_cases = single_completed + multi_completed

    passed_claims = sum(
        1
        for result in results
        if result.get("passed") is True
    )

    print("\n" + "=" * 75)
    print("BENCHMARK SUMMARY")
    print("=" * 75)

    print(f"Total cases:          {total_cases}")
    print(f"Completed cases:      {completed_cases}")
    print(f"Completed claims:     {len([r for r in results if r.get('expected') in LABELS])}")
    print(f"Correct verdicts:     {passed_claims}")
    print(f"Failed/errors:        {len(failures)}")

    metrics = calculate_metrics(results)

    print("\nCLAIM-LEVEL METRICS")
    print("-" * 50)

    print(f"Evaluated claims:          {metrics['evaluated_claims']}")
    print(f"Accuracy:                  {metrics['accuracy']:.2%}")
    print(
        f"False acceptance rate:     "
        f"{metrics['false_acceptance_rate']:.2%}"
    )
    print(
        f"False rejection rate:      "
        f"{metrics['false_rejection_rate']:.2%}"
    )
    print(
        f"Over-rejection rate:       "
        f"{metrics['over_rejection_rate']:.2%}"
    )
    print(
        f"Over-abstention rate:      "
        f"{metrics['over_abstention_rate']:.2%}"
    )

    print("\nPER-CLASS METRICS")

    for label, values in metrics["per_class"].items():
        print(
            f"{label:12} "
            f"Precision: {values['precision']:.2%} | "
            f"Recall: {values['recall']:.2%} | "
            f"F1: {values['f1']:.2%}"
        )

    print("\nCONFUSION MATRIX")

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

    if failures:
        print("\nFAILED CASES")

        for failure in failures:
            actual = failure.get(
                "actual",
                failure.get("error", "Unknown error"),
            )

            print(f"- {failure['name']}: {actual}")

    output = {
        "total_cases": total_cases,
        "completed_cases": completed_cases,
        "completed_claims": metrics["evaluated_claims"],
        "correct_verdicts": passed_claims,
        "failures": failures,
        "results": results,
        "metrics": metrics,
    }

    output_path = Path(
        "data/evaluation/faithfulness_adversarial_results.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8",
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
