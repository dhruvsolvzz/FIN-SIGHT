
from types import SimpleNamespace

import pytest

from app.schemas.answer import AnswerClaim, GeneratedAnswer
from app.schemas.citation_quality import (
    CitationAssessment,
    CitationQualityReport,
)
from app.services.citation_quality_evaluator import (
    CitationQualityEvaluator,
)
from app.services.context_builder import (
    EvidenceContext,
    EvidenceItem,
    EvidenceSource,
)


class FakeLLM:
    def __init__(self, report):
        self.report = report
        self.calls = 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.report


def make_evidence(evidence_id, content):
    return EvidenceItem(
        evidence_id=evidence_id,
        content=content,
        source=EvidenceSource(
            chunk_id=f"chunk-{evidence_id}",
            document_id="document-1",
            page_numbers=[3],
            table_index=1,
            table_label="Balance Sheet",
            row_index=10,
            chunk_type="table_row",
            section="ASSETS",
            parent_label=None,
            retrieval_score=0.95,
            needs_review=False,
        ),
    )


def make_answer(citations):
    return GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Total assets in 1997 were $27,275,300.",
                citations=citations,
            )
        ],
        insufficient_evidence=False,
    )


def make_context(evidence):
    return EvidenceContext(
        question="What were total assets in 1997?",
        evidence=evidence,
    )


def make_report(*assessments):
    return CitationQualityReport(
        assessments=list(assessments)
    )


def assessment(citation_id, verdict="relevant"):
    return CitationAssessment(
        claim_index=0,
        citation_id=citation_id,
        verdict=verdict,
        explanation="Assessment based on the supplied evidence.",
    )


def test_evaluates_relevant_citation():
    report = make_report(assessment("E1"))

    llm = FakeLLM(report)
    evaluator = CitationQualityEvaluator(llm=llm)

    result = evaluator.evaluate(
        make_answer(["E1"]),
        make_context([
            make_evidence(
                "E1",
                "Total assets in 1997 were $27,275,300.",
            )
        ]),
    )

    assert result.assessments[0].verdict == "relevant"
    assert llm.calls == 1


def test_evaluates_irrelevant_citation():
    report = make_report(
        assessment("E1", "irrelevant")
    )

    evaluator = CitationQualityEvaluator(
        llm=FakeLLM(report)
    )

    result = evaluator.evaluate(
        make_answer(["E1"]),
        make_context([
            make_evidence(
                "E1",
                "Total liabilities in 1997 were $24,664,500.",
            )
        ]),
    )

    assert result.assessments[0].verdict == "irrelevant"


def test_evaluates_multiple_citations():
    report = make_report(
        assessment("E1", "relevant"),
        assessment("E2", "irrelevant"),
    )

    evaluator = CitationQualityEvaluator(
        llm=FakeLLM(report)
    )

    result = evaluator.evaluate(
        make_answer(["E1", "E2"]),
        make_context([
            make_evidence(
                "E1",
                "Total assets were $27,275,300.",
            ),
            make_evidence(
                "E2",
                "Total liabilities were $24,664,500.",
            ),
        ]),
    )

    assert len(result.assessments) == 2
    assert result.assessments[0].verdict == "relevant"
    assert result.assessments[1].verdict == "irrelevant"


def test_unknown_citation_rejected_before_llm():
    llm = FakeLLM(make_report())
    evaluator = CitationQualityEvaluator(llm=llm)

    with pytest.raises(ValueError, match="unknown evidence"):
        evaluator.evaluate(
            make_answer(["E99"]),
            make_context([
                make_evidence("E1", "Some evidence.")
            ]),
        )

    assert llm.calls == 0


def test_duplicate_citation_rejected_before_llm():
    llm = FakeLLM(make_report())
    evaluator = CitationQualityEvaluator(llm=llm)

    with pytest.raises(ValueError, match="Duplicate citation"):
        evaluator.evaluate(
            make_answer(["E1", "E1"]),
            make_context([
                make_evidence("E1", "Some evidence.")
            ]),
        )

    assert llm.calls == 0


def test_missing_assessment_rejected():
    report = make_report(assessment("E1"))

    evaluator = CitationQualityEvaluator(
        llm=FakeLLM(report)
    )

    with pytest.raises(ValueError, match="exactly one assessment"):
        evaluator.evaluate(
            make_answer(["E1", "E2"]),
            make_context([
                make_evidence("E1", "Evidence one."),
                make_evidence("E2", "Evidence two."),
            ]),
        )


def test_duplicate_assessment_rejected():
    report = make_report(
        assessment("E1"),
        assessment("E1"),
    )

    evaluator = CitationQualityEvaluator(
        llm=FakeLLM(report)
    )

    with pytest.raises(ValueError, match="duplicate assessments"):
        evaluator.evaluate(
            make_answer(["E1"]),
            make_context([
                make_evidence("E1", "Evidence one.")
            ]),
        )


def test_empty_answer_skips_llm():
    llm = FakeLLM(make_report())
    evaluator = CitationQualityEvaluator(llm=llm)

    answer = GeneratedAnswer(
        claims=[],
        insufficient_evidence=True,
    )

    result = evaluator.evaluate(
        answer,
        make_context([]),
    )

    assert result.assessments == []
    assert llm.calls == 0
