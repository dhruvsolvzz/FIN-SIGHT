
import json
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pytest

from qdrant_client.models import Distance

from app.services.embedding_service import MODEL_NAME
from app.services.qdrant_store import QdrantStore
from app.services.vector_ingestion import (
    ingest_embedding_artifact,
)


DOCUMENT_ID = "25ad5689-6cd4-4fea-ba66-61f7596197ea"

VECTOR_DIMENSION = 384


# =========================================================
# TEST ARTIFACT FACTORY
# =========================================================

def create_test_artifact(
    tmp_path,
    embeddings=None,
    model_name=MODEL_NAME,
    duplicate_ids=False,
):
    """Create a small, valid NPZ artifact for Qdrant tests."""

    number_of_chunks = 3

    if embeddings is None:

        embeddings = np.zeros(
            (number_of_chunks, VECTOR_DIMENSION),
            dtype=np.float32,
        )

        for index in range(number_of_chunks):
            embeddings[index, index] = 1.0

    dimension = embeddings.shape[1]

    chunk_ids = [
        str(
            uuid5(
                NAMESPACE_URL,
                f"test-finsight-chunk-{index}",
            )
        )
        for index in range(number_of_chunks)
    ]

    if duplicate_ids:
        chunk_ids[1] = chunk_ids[0]

    records = []

    for index, chunk_id in enumerate(chunk_ids):

        records.append(
            {
                "chunk_id": chunk_id,
                "document_id": DOCUMENT_ID,
                "chunk_type": "financial_table_row",
                "content": (
                    f"Table: Balance Sheet\n"
                    f"Metric: Test Metric {index}\n"
                    f"1997: {100 + index}"
                ),
                "source": {
                    "document_id": DOCUMENT_ID,
                    "source_type": "financial_table_row",
                    "page_numbers": [3],
                    "table_index": 1,
                    "row_index": index,
                    "provenance": {
                        "row": {
                            "source_rows": [index],
                            "cell_bboxes": [],
                            "raw_cells": [
                                {"row": index, "col": 0}
                            ],
                        }
                    },
                },
                "table_context": {
                    "table_index": 1,
                    "table_label": "Balance Sheet",
                    "section": "ASSETS",
                    "parent_label": None,
                    "column_headers": ["1997", "1996"],
                },
                "raw_label": f"Test Metric {index}",
                "normalized_label": None,
                "label_continuation_candidates": [],
                "column_values": [
                    {
                        "column_index": 1,
                        "column_header": "1997",
                        "raw_value": str(100 + index),
                    }
                ],
                "normalized_values": {
                    "1997": str(100 + index),
                },
                "normalization": {
                    "applied": False,
                    "reason": None,
                    "source_rows": [],
                    "original_fragments": [],
                },
                "raw_cells": [
                    {
                        "row": index,
                        "col": 0,
                        "text": f"Test Metric {index}",
                        "bbox": None,
                    }
                ],
                "needs_review": index == 2,
                "review_reasons": (
                    ["Requires verification"]
                    if index == 2
                    else []
                ),
            }
        )

    manifest = {
        "schema_name": "FinSightEmbeddingArtifact",
        "document_id": DOCUMENT_ID,
        "source_schema_name": "FinSightNormalizedDocument",
        "source_version": "1.12.0",
        "chunk_count": number_of_chunks,
        "model_name": model_name,
        "embedding_dimension": dimension,
        "vector_dtype": "float32",
        "normalized": True,
        "distance_metric": "Cosine",
        "passage_instruction": None,
        "batch_size": 32,
        "review_chunk_count": 1,
    }

    artifact_path = (
        tmp_path / "test_embeddings.npz"
    )

    with artifact_path.open("wb") as file:

        np.savez_compressed(
            file,
            embeddings=embeddings.astype(np.float32),
            chunk_ids=np.asarray(
                chunk_ids,
                dtype=np.str_,
            ),
            records_json=np.asarray(
                json.dumps(records),
                dtype=np.str_,
            ),
            manifest_json=np.asarray(
                json.dumps(manifest),
                dtype=np.str_,
            ),
        )

    return artifact_path, chunk_ids


# =========================================================
# QDRANT FIXTURE
# =========================================================

@pytest.fixture
def qdrant_store(tmp_path):

    with QdrantStore(
        storage_path=tmp_path / "qdrant",
        collection_name="test_financial_chunks",
        vector_size=VECTOR_DIMENSION,
    ) as store:

        yield store


# =========================================================
# BASIC INGESTION
# =========================================================

def test_uploads_all_vectors(
    tmp_path,
    qdrant_store,
):
    artifact_path, chunk_ids = create_test_artifact(
        tmp_path
    )

    report = ingest_embedding_artifact(
        artifact_path,
        qdrant_store,
    )

    assert report.points_uploaded == 3

    assert report.points_verified == 3

    assert report.collection_point_count == 3

    assert report.collection_created is True

    assert report.batches_uploaded == 1

    assert set(chunk_ids)


def test_collection_uses_cosine_distance(
    tmp_path,
    qdrant_store,
):
    artifact_path, _ = create_test_artifact(
        tmp_path
    )

    ingest_embedding_artifact(
        artifact_path,
        qdrant_store,
    )

    info = qdrant_store.get_collection_info()

    assert info.config.params.vectors.size == 384

    assert (
        info.config.params.vectors.distance
        == Distance.COSINE
    )


# =========================================================
# BATCHING
# =========================================================

def test_vectors_are_uploaded_in_batches(
    tmp_path,
    qdrant_store,
):
    artifact_path, _ = create_test_artifact(
        tmp_path
    )

    report = ingest_embedding_artifact(
        artifact_path,
        qdrant_store,
        batch_size=1,
    )

    assert report.points_uploaded == 3

    assert report.batches_uploaded == 3

    assert report.points_verified == 3


def test_invalid_batch_size_is_rejected(
    tmp_path,
    qdrant_store,
):
    artifact_path, _ = create_test_artifact(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match="Batch size",
    ):
        ingest_embedding_artifact(
            artifact_path,
            qdrant_store,
            batch_size=0,
        )


# =========================================================
# IDEMPOTENCY
# =========================================================

def test_reingestion_does_not_create_duplicates(
    tmp_path,
    qdrant_store,
):
    artifact_path, _ = create_test_artifact(
        tmp_path
    )

    first = ingest_embedding_artifact(
        artifact_path,
        qdrant_store,
    )

    second = ingest_embedding_artifact(
        artifact_path,
        qdrant_store,
    )

    assert first.points_uploaded == 3

    assert second.points_uploaded == 3

    assert second.collection_created is False

    assert second.points_verified == 3

    assert second.collection_point_count == 3


# =========================================================
# PAYLOAD AND PROVENANCE
# =========================================================

def test_financial_payload_is_preserved(
    tmp_path,
    qdrant_store,
):
    artifact_path, chunk_ids = create_test_artifact(
        tmp_path
    )

    ingest_embedding_artifact(
        artifact_path,
        qdrant_store,
    )

    points = qdrant_store.client.retrieve(
        collection_name=qdrant_store.collection_name,
        ids=chunk_ids,
        with_payload=True,
        with_vectors=False,
    )

    assert len(points) == 3

    by_id = {
        point.payload["chunk_id"]: point
        for point in points
    }

    point = by_id[chunk_ids[0]]

    payload = point.payload

    assert payload["document_id"] == DOCUMENT_ID

    assert payload["chunk_type"] == "financial_table_row"

    assert payload["table_index"] == 1

    assert payload["row_index"] == 0

    assert payload["table_label"] == "Balance Sheet"

    assert payload["section"] == "ASSETS"

    assert payload["page_numbers"] == [3]

    assert payload["embedding_model"] == MODEL_NAME

    assert payload["embedding_dimension"] == 384

    assert payload["raw_cells"][0]["text"] == "Test Metric 0"

    assert payload["source"]["provenance"]["row"][
        "source_rows"
    ] == [0]


def test_review_metadata_is_preserved(
    tmp_path,
    qdrant_store,
):
    artifact_path, chunk_ids = create_test_artifact(
        tmp_path
    )

    ingest_embedding_artifact(
        artifact_path,
        qdrant_store,
    )

    point = qdrant_store.client.retrieve(
        collection_name=qdrant_store.collection_name,
        ids=[chunk_ids[2]],
        with_payload=True,
        with_vectors=False,
    )[0]

    assert point.payload["needs_review"] is True

    assert point.payload["review_reasons"] == [
        "Requires verification"
    ]


# =========================================================
# ARTIFACT VALIDATION
# =========================================================

def test_wrong_model_is_rejected(
    tmp_path,
    qdrant_store,
):
    artifact_path, _ = create_test_artifact(
        tmp_path,
        model_name="some-other-embedding-model",
    )

    with pytest.raises(
        ValueError,
        match="model mismatch",
    ):
        ingest_embedding_artifact(
            artifact_path,
            qdrant_store,
        )

    assert not qdrant_store.client.collection_exists(
        qdrant_store.collection_name
    )


def test_duplicate_chunk_ids_are_rejected(
    tmp_path,
    qdrant_store,
):
    artifact_path, _ = create_test_artifact(
        tmp_path,
        duplicate_ids=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate chunk IDs",
    ):
        ingest_embedding_artifact(
            artifact_path,
            qdrant_store,
        )


def test_non_normalized_vectors_are_rejected(
    tmp_path,
    qdrant_store,
):
    embeddings = np.ones(
        (3, VECTOR_DIMENSION),
        dtype=np.float32,
    )

    artifact_path, _ = create_test_artifact(
        tmp_path,
        embeddings=embeddings,
    )

    with pytest.raises(
        ValueError,
        match="not unit-normalized",
    ):
        ingest_embedding_artifact(
            artifact_path,
            qdrant_store,
        )


def test_wrong_vector_dimension_is_rejected(
    tmp_path,
    qdrant_store,
):
    embeddings = np.zeros(
        (3, 128),
        dtype=np.float32,
    )

    for index in range(3):
        embeddings[index, index] = 1.0

    artifact_path, _ = create_test_artifact(
        tmp_path,
        embeddings=embeddings,
    )

    with pytest.raises(
        ValueError,
        match="dimension mismatch",
    ):
        ingest_embedding_artifact(
            artifact_path,
            qdrant_store,
        )
