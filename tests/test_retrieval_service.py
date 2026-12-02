
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pytest

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.services.qdrant_store import QdrantStore
from app.services.retrieval_service import RetrievalService


DIMENSION = 384


class FakeEmbeddingService:
    """Deterministic query encoder for retrieval tests."""

    expected_dimension = DIMENSION

    def __init__(self):
        self.received_queries = []

    def encode_queries(self, queries):
        self.received_queries.extend(queries)

        vectors = np.zeros(
            (len(queries), DIMENSION),
            dtype=np.float32,
        )

        for index in range(len(queries)):
            vectors[index, 0] = 1.0

        return vectors


def make_id(value: str) -> str:
    return str(
        uuid5(NAMESPACE_URL, value)
    )


@pytest.fixture
def retrieval_setup():
    client = QdrantClient(":memory:")

    store = QdrantStore(
        collection_name="test_retrieval",
        vector_size=DIMENSION,
        client=client,
    )

    store.ensure_collection()

    embedding_service = FakeEmbeddingService()

    retrieval = RetrievalService(
        store=store,
        embedding_service=embedding_service,
    )

    points = [
        PointStruct(
            id=make_id("assets"),
            vector=[1.0] + [0.0] * (DIMENSION - 1),
            payload={
                "chunk_id": make_id("assets"),
                "document_id": "document-A",
                "content": (
                    "Table: Balance Sheet\n"
                    "Section: ASSETS\n"
                    "Metric: Total Assets\n"
                    "1997: $27,275,300"
                ),
                "chunk_type": "financial_table_row",
                "needs_review": False,
                "page_numbers": [3],
                "table_index": 1,
                "row_index": 10,
                "table_label": "Balance Sheet",
                "section": "ASSETS",
                "parent_label": None,
            },
        ),
        PointStruct(
            id=make_id("liabilities"),
            vector=[0.0, 1.0] + [0.0] * (DIMENSION - 2),
            payload={
                "chunk_id": make_id("liabilities"),
                "document_id": "document-A",
                "content": (
                    "Table: Balance Sheet\n"
                    "Section: LIABILITIES\n"
                    "Metric: Total Liabilities\n"
                    "1997: 24,664,500"
                ),
                "chunk_type": "financial_table_row",
                "needs_review": False,
                "page_numbers": [3],
                "table_index": 1,
                "row_index": 16,
                "table_label": "Balance Sheet",
                "section": "LIABILITIES",
                "parent_label": None,
            },
        ),
        PointStruct(
            id=make_id("review"),
            vector=[1.0] + [0.0] * (DIMENSION - 1),
            payload={
                "chunk_id": make_id("review"),
                "document_id": "document-A",
                "content": "Unverified financial record.",
                "chunk_type": "standalone_financial_text",
                "needs_review": True,
                "page_numbers": [4],
                "table_index": None,
                "row_index": None,
                "table_label": None,
                "section": None,
                "parent_label": None,
            },
        ),
        PointStruct(
            id=make_id("other_document"),
            vector=[1.0] + [0.0] * (DIMENSION - 1),
            payload={
                "chunk_id": make_id("other_document"),
                "document_id": "document-B",
                "content": "Other document financial record.",
                "chunk_type": "financial_table_row",
                "needs_review": False,
                "page_numbers": [2],
                "table_index": 0,
                "row_index": 4,
                "table_label": "Cash Activity",
                "section": "RECEIPTS",
                "parent_label": None,
            },
        ),
    ]

    client.upsert(
        collection_name=store.collection_name,
        points=points,
        wait=True,
    )

    try:
        yield retrieval, embedding_service, store

    finally:
        client.close()


# =====================================================
# BASIC RETRIEVAL
# =====================================================

def test_retrieves_relevant_financial_chunk(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "What were total assets in 1997?",
        top_k=2,
        document_id="document-A",
    )

    assert len(results) == 2

    assert results[0].table_label == "Balance Sheet"

    assert "27,275,300" in results[0].content

    assert results[0].score >= results[1].score


def test_returns_structured_provenance(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "Total assets",
        top_k=1,
        document_id="document-A",
    )

    result = results[0]

    assert result.page_numbers == [3]

    assert result.table_index == 1

    assert result.row_index == 10

    assert result.section == "ASSETS"

    assert result.needs_review is False

    assert result.chunk_id == result.payload["chunk_id"]


def test_query_embedding_is_generated(
    retrieval_setup,
):
    retrieval, embedding_service, _ = retrieval_setup

    query = "What were total assets in 1997?"

    retrieval.search(
        query,
        document_id="document-A",
    )

    assert embedding_service.received_queries == [
        query
    ]


# =====================================================
# METADATA FILTERS
# =====================================================

def test_filters_by_document_id(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "financial information",
        top_k=10,
        document_id="document-A",
    )

    assert results

    assert all(
        result.document_id == "document-A"
        for result in results
    )


def test_filters_by_table_index(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "financial information",
        top_k=10,
        table_index=1,
        include_review=True,
    )

    assert results

    assert all(
        result.table_index == 1
        for result in results
    )


def test_filters_by_section(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "financial information",
        top_k=10,
        section="ASSETS",
    )

    assert len(results) == 1

    assert results[0].section == "ASSETS"


def test_filters_by_page_number(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "financial information",
        top_k=10,
        page_number=4,
        include_review=True,
    )

    assert len(results) == 1

    assert results[0].page_numbers == [4]


def test_filters_by_chunk_type(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "financial information",
        top_k=10,
        chunk_type="standalone_financial_text",
        include_review=True,
    )

    assert len(results) == 1

    assert (
        results[0].chunk_type
        == "standalone_financial_text"
    )


# =====================================================
# REVIEW HANDLING
# =====================================================

def test_review_chunks_are_excluded_by_default(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "financial information",
        top_k=10,
        document_id="document-A",
    )

    assert all(
        not result.needs_review
        for result in results
    )

    assert all(
        result.chunk_type != "standalone_financial_text"
        for result in results
    )


def test_review_chunks_can_be_included(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    results = retrieval.search(
        "financial information",
        top_k=10,
        document_id="document-A",
        include_review=True,
    )

    review_results = [
        result
        for result in results
        if result.needs_review
    ]

    assert len(review_results) == 1


# =====================================================
# SEARCH VALIDATION
# =====================================================

def test_empty_query_is_rejected(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        retrieval.search("   ")


def test_invalid_top_k_is_rejected(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    with pytest.raises(
        ValueError,
        match="top_k",
    ):
        retrieval.search(
            "Total assets",
            top_k=0,
        )


def test_invalid_table_index_is_rejected(
    retrieval_setup,
):
    retrieval, _, _ = retrieval_setup

    with pytest.raises(
        ValueError,
        match="table_index",
    ):
        retrieval.search(
            "Total assets",
            table_index=-1,
        )


def test_missing_collection_is_rejected():
    client = QdrantClient(":memory:")

    try:
        store = QdrantStore(
            collection_name="missing_collection",
            vector_size=DIMENSION,
            client=client,
        )

        retrieval = RetrievalService(
            store=store,
            embedding_service=FakeEmbeddingService(),
        )

        with pytest.raises(
            RuntimeError,
            match="does not exist",
        ):
            retrieval.search("Total assets")

    finally:
        client.close()


def test_embedding_dimension_mismatch_is_rejected():

    client = QdrantClient(":memory:")

    try:
        store = QdrantStore(
            collection_name="dimension_test",
            vector_size=384,
            client=client,
        )

        class WrongDimensionEmbeddingService:
            expected_dimension = 768

        with pytest.raises(
            ValueError,
            match="dimensions differ",
        ):
            RetrievalService(
                store=store,
                embedding_service=WrongDimensionEmbeddingService(),
            )

    finally:
        client.close()
