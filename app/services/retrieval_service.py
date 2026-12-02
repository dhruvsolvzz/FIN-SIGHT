
from dataclasses import dataclass
from typing import Any

import numpy as np

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
)

from app.services.embedding_service import EmbeddingService
from app.services.qdrant_store import QdrantStore


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved financial chunk and its Qdrant relevance score."""

    chunk_id: str
    score: float
    content: str
    document_id: str
    chunk_type: str

    page_numbers: list[int]

    table_index: int | None
    row_index: int | None

    table_label: str | None
    section: str | None
    parent_label: str | None

    needs_review: bool

    payload: dict[str, Any]


class RetrievalService:
    """
    Semantic retrieval for FinSight.

    Responsibilities:
    - Embed user questions.
    - Search Qdrant.
    - Apply financial metadata filters.
    - Return ranked chunks with provenance.

    Does not:
    - Generate LLM answers.
    - Perform financial calculations.
    - Modify stored vectors.
    """

    def __init__(
        self,
        store: QdrantStore,
        embedding_service: EmbeddingService,
    ) -> None:

        self.store = store
        self.embedding_service = embedding_service

        if (
            self.store.vector_size
            != self.embedding_service.expected_dimension
        ):
            raise ValueError(
                "Qdrant and embedding-service dimensions differ. "
                f"Qdrant: {self.store.vector_size}, "
                f"Embedding: "
                f"{self.embedding_service.expected_dimension}."
            )

    # =====================================================
    # FILTER CONSTRUCTION
    # =====================================================

    @staticmethod
    def _build_filter(
        document_id: str | None = None,
        table_index: int | None = None,
        section: str | None = None,
        page_number: int | None = None,
        chunk_type: str | None = None,
        include_review: bool = False,
    ) -> Filter | None:
        """
        Build exact-match Qdrant payload filters.

        All supplied conditions are combined using AND.
        """

        conditions = []

        if document_id is not None:
            conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchValue(
                        value=document_id
                    ),
                )
            )

        if table_index is not None:
            conditions.append(
                FieldCondition(
                    key="table_index",
                    match=MatchValue(
                        value=table_index
                    ),
                )
            )

        if section is not None:
            conditions.append(
                FieldCondition(
                    key="section",
                    match=MatchValue(
                        value=section
                    ),
                )
            )

        if page_number is not None:
            conditions.append(
                FieldCondition(
                    key="page_numbers",
                    match=MatchValue(
                        value=page_number
                    ),
                )
            )

        if chunk_type is not None:
            conditions.append(
                FieldCondition(
                    key="chunk_type",
                    match=MatchValue(
                        value=chunk_type
                    ),
                )
            )

        # Unverified records are excluded by default.
        if not include_review:
            conditions.append(
                FieldCondition(
                    key="needs_review",
                    match=MatchValue(
                        value=False
                    ),
                )
            )

        if not conditions:
            return None

        return Filter(
            must=conditions
        )

    # =====================================================
    # INPUT VALIDATION
    # =====================================================

    @staticmethod
    def _validate_search_inputs(
        query: str,
        top_k: int,
        table_index: int | None,
        page_number: int | None,
        section: str | None,
        chunk_type: str | None,
    ) -> None:

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        if table_index is not None:
            if (
                not isinstance(table_index, int)
                or isinstance(table_index, bool)
                or table_index < 0
            ):
                raise ValueError(
                    "table_index must be a non-negative integer."
                )

        if page_number is not None:
            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number <= 0
            ):
                raise ValueError(
                    "page_number must be a positive integer."
                )

        if section is not None:
            if not isinstance(section, str) or not section.strip():
                raise ValueError(
                    "section cannot be empty."
                )

        if chunk_type is not None:
            allowed_types = {
                "financial_table_row",
                "standalone_financial_text",
            }

            if chunk_type not in allowed_types:
                raise ValueError(
                    f"Unsupported chunk_type: {chunk_type}"
                )

    # =====================================================
    # RESULT MAPPING
    # =====================================================

    @staticmethod
    def _map_result(
        point: Any,
    ) -> RetrievalResult:

        payload = point.payload

        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Qdrant point {point.id} has no valid payload."
            )

        content = payload.get("content")
        document_id = payload.get("document_id")
        chunk_type = payload.get("chunk_type")

        if not isinstance(content, str) or not content:
            raise RuntimeError(
                f"Retrieved point {point.id} has no content."
            )

        if not isinstance(document_id, str):
            raise RuntimeError(
                f"Retrieved point {point.id} has no document ID."
            )

        if not isinstance(chunk_type, str):
            raise RuntimeError(
                f"Retrieved point {point.id} has no chunk type."
            )

        return RetrievalResult(
            chunk_id=str(point.id),
            score=float(point.score),
            content=content,
            document_id=document_id,
            chunk_type=chunk_type,
            page_numbers=payload.get("page_numbers") or [],
            table_index=payload.get("table_index"),
            row_index=payload.get("row_index"),
            table_label=payload.get("table_label"),
            section=payload.get("section"),
            parent_label=payload.get("parent_label"),
            needs_review=payload.get("needs_review", False),
            payload=payload,
        )

    # =====================================================
    # SEARCH
    # =====================================================

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
        table_index: int | None = None,
        section: str | None = None,
        page_number: int | None = None,
        chunk_type: str | None = None,
        include_review: bool = False,
    ) -> list[RetrievalResult]:
        """
        Search financial chunks using dense vector similarity.

        Args:
            query: Natural-language financial question.
            top_k: Maximum number of results.
            document_id: Optional document filter.
            table_index: Optional zero-based table filter.
            section: Optional exact accounting section.
            page_number: Optional PDF page filter.
            chunk_type: Optional chunk type filter.
            include_review: Include unverified records when True.

        Returns:
            Ranked financial chunks with scores and provenance.
        """

        self._validate_search_inputs(
            query=query,
            top_k=top_k,
            table_index=table_index,
            page_number=page_number,
            section=section,
            chunk_type=chunk_type,
        )

        # -------------------------------------------------
        # 1. Verify the collection exists.
        # -------------------------------------------------

        if not self.store.client.collection_exists(
            collection_name=self.store.collection_name
        ):
            raise RuntimeError(
                f"Qdrant collection does not exist: "
                f"{self.store.collection_name}"
            )

        # -------------------------------------------------
        # 2. Generate query embedding.
        # -------------------------------------------------

        query_vectors = self.embedding_service.encode_queries(
            [query.strip()]
        )

        query_vector = np.asarray(
            query_vectors,
            dtype=np.float32,
        )

        if query_vector.shape != (
            1,
            self.store.vector_size,
        ):
            raise ValueError(
                f"Invalid query embedding shape: "
                f"{query_vector.shape}"
            )

        if not np.isfinite(query_vector).all():
            raise ValueError(
                "Query embedding contains non-finite values."
            )

        # -------------------------------------------------
        # 3. Build metadata filters.
        # -------------------------------------------------

        query_filter = self._build_filter(
            document_id=document_id,
            table_index=table_index,
            section=section,
            page_number=page_number,
            chunk_type=chunk_type,
            include_review=include_review,
        )

        # -------------------------------------------------
        # 4. Search Qdrant.
        # -------------------------------------------------

        response = self.store.client.query_points(
            collection_name=self.store.collection_name,
            query=query_vector[0].tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        # -------------------------------------------------
        # 5. Map results into application objects.
        # -------------------------------------------------

        return [
            self._map_result(point)
            for point in response.points
        ]
