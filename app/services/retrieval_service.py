
import re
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


RRF_K = 60

QUERY_STOPWORDS = {
    "what",
    "was",
    "were",
    "is",
    "are",
    "the",
    "a",
    "an",
    "in",
    "on",
    "at",
    "of",
    "for",
    "during",
    "to",
    "from",
    "do",
    "does",
    "did",
    "me",
    "please",
    "show",
    "tell",
    "find",
    "give",
}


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
    - Generate normalized query variants.
    - Search Qdrant.
    - Fuse ranked results using Reciprocal Rank Fusion.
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
                f"Embedding: {self.embedding_service.expected_dimension}."
            )

    # =====================================================
    # QUERY EXPANSION
    # =====================================================

    @staticmethod
    def _build_query_variants(query: str) -> list[str]:
        """
        Generate the original query and a normalized variant.

        The original query preserves natural-language context.
        The normalized query removes common conversational words.

        Duplicate variants are removed.
        """

        original = query.strip()

        tokens = re.findall(
            r"\w+",
            original.lower(),
            flags=re.UNICODE,
        )

        normalized_tokens = [
            token
            for token in tokens
            if token not in QUERY_STOPWORDS
        ]

        normalized = " ".join(normalized_tokens)

        variants = [original]

        if normalized and normalized.casefold() != original.casefold():
            variants.append(normalized)

        # Defensive deduplication.
        unique_variants = []
        seen = set()

        for variant in variants:
            key = variant.casefold()

            if key not in seen:
                seen.add(key)
                unique_variants.append(variant)

        return unique_variants

    # =====================================================
    # RECIPROCAL RANK FUSION
    # =====================================================

    @staticmethod
    def _fuse_results(
        ranked_results: list[list[Any]],
    ) -> list[Any]:
        """
        Merge multiple ranked Qdrant result lists using RRF.

        RRF formula:

            score = sum(1 / (k + rank))

        Rank starts at 1.

        Duplicate chunks are counted once per result list.
        The point with the highest original Qdrant similarity
        score is retained for each chunk.
        """

        fused_scores: dict[str, float] = {}
        best_points: dict[str, Any] = {}

        for result_list in ranked_results:

            seen_in_list = set()

            for rank, point in enumerate(result_list, start=1):

                point_id = str(point.id)

                # A result must not contribute twice
                # within the same ranked list.
                if point_id in seen_in_list:
                    continue

                seen_in_list.add(point_id)

                rrf_score = 1.0 / (RRF_K + rank)

                fused_scores[point_id] = (
                    fused_scores.get(point_id, 0.0)
                    + rrf_score
                )

                existing_point = best_points.get(point_id)

                if (
                    existing_point is None
                    or float(point.score)
                    > float(existing_point.score)
                ):
                    best_points[point_id] = point

        ranked_ids = sorted(
            fused_scores,
            key=lambda point_id: (
                -fused_scores[point_id],
                -float(best_points[point_id].score),
                point_id,
            ),
        )

        return [
            best_points[point_id]
            for point_id in ranked_ids
        ]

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

        conditions = []

        if document_id is not None:
            conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            )

        if table_index is not None:
            conditions.append(
                FieldCondition(
                    key="table_index",
                    match=MatchValue(value=table_index),
                )
            )

        if section is not None:
            conditions.append(
                FieldCondition(
                    key="section",
                    match=MatchValue(value=section),
                )
            )

        if page_number is not None:
            conditions.append(
                FieldCondition(
                    key="page_numbers",
                    match=MatchValue(value=page_number),
                )
            )

        if chunk_type is not None:
            conditions.append(
                FieldCondition(
                    key="chunk_type",
                    match=MatchValue(value=chunk_type),
                )
            )

        if not include_review:
            conditions.append(
                FieldCondition(
                    key="needs_review",
                    match=MatchValue(value=False),
                )
            )

        if not conditions:
            return None

        return Filter(must=conditions)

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
            raise ValueError("Search query cannot be empty.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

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
                raise ValueError("section cannot be empty.")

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
    # EMBEDDING VALIDATION
    # =====================================================

    def _encode_query(self, query: str) -> list[float]:
        """Encode and validate one query vector."""

        query_vectors = self.embedding_service.encode_queries(
            [query]
        )

        query_vector = np.asarray(
            query_vectors,
            dtype=np.float32,
        )

        expected_shape = (
            1,
            self.store.vector_size,
        )

        if query_vector.shape != expected_shape:
            raise ValueError(
                f"Invalid query embedding shape: "
                f"{query_vector.shape}. "
                f"Expected: {expected_shape}."
            )

        if not np.isfinite(query_vector).all():
            raise ValueError(
                "Query embedding contains non-finite values."
            )

        return query_vector[0].tolist()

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

        self._validate_search_inputs(
            query=query,
            top_k=top_k,
            table_index=table_index,
            page_number=page_number,
            section=section,
            chunk_type=chunk_type,
        )

        # 1. Verify collection exists.
        if not self.store.client.collection_exists(
            collection_name=self.store.collection_name
        ):
            raise RuntimeError(
                f"Qdrant collection does not exist: "
                f"{self.store.collection_name}"
            )

        # 2. Build metadata filters once.
        query_filter = self._build_filter(
            document_id=document_id,
            table_index=table_index,
            section=section,
            page_number=page_number,
            chunk_type=chunk_type,
            include_review=include_review,
        )

        # 3. Generate original and normalized queries.
        query_variants = self._build_query_variants(query)

        # 4. Retrieve candidates independently for each variant.
        ranked_results = []

        for query_variant in query_variants:

            query_vector = self._encode_query(query_variant)

            response = self.store.client.query_points(
                collection_name=self.store.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )

            ranked_results.append(response.points)

        # 5. Fuse ranked lists.
        fused_points = self._fuse_results(ranked_results)

        # 6. Map fused results and enforce final top_k.
        return [
            self._map_result(point)
            for point in fused_points[:top_k]
        ]
