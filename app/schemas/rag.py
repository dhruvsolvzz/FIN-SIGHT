from pydantic import BaseModel, ConfigDict

from app.services.context_builder import EvidenceItem


class RAGResponse(BaseModel):
    """Validated response returned by the retrieval-augmented pipeline."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[str]
    insufficient_evidence: bool
    citation_valid: bool
    citation_errors: list[str]
    evidence: list[EvidenceItem]
    retrieval_count: int
