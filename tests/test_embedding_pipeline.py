
import json

import numpy as np
import pytest

from app.schemas.chunk import (
    ChunkedDocument,
    ChunkSource,
    FinancialChunk,
)

from app.services.embedding_pipeline import (
    generate_document_embeddings,
    inspect_embedding_artifact,
    load_chunked_document,
    save_embedding_artifact,
)


DOCUMENT_ID = "test-financial-document"


# =========================================================
# FIXTURES
# =========================================================

class FakeEmbeddingService:
    """Deterministic embedding-service substitute."""

    model_name = "fake-bge-model"
    batch_size = 2
    embedding_dimension = 384

    def __init__(self, output=None):
        self.output = output
        self.received_texts = []

    def encode_passages(self, passages):
        self.received_texts = list(passages)

        if self.output is not None:
            return self.output

        vectors = np.zeros(
            (len(passages), 384),
            dtype=np.float32,
        )

        for index in range(len(passages)):
            vectors[index, index] = 1.0

        return vectors


@pytest.fixture
def chunked_document():

    table_chunk = FinancialChunk(
        chunk_id="chunk-001",
        document_id=DOCUMENT_ID,
        chunk_type="financial_table_row",
        content=(
            "Table: Balance Sheet\n"
            "Metric: Total Assets\n"
            "1997: 27,275,300"
        ),
        source=ChunkSource(
            document_id=DOCUMENT_ID,
            source_type="financial_table_row",
            page_numbers=[3],
            table_index=1,
            row_index=10,
            provenance={
                "reconstructed_source_rows": [10]
            },
        ),
    )

    review_chunk = FinancialChunk(
        chunk_id="chunk-002",
        document_id=DOCUMENT_ID,
        chunk_type="standalone_financial_text",
        content="RETAINED EARNINGS, End of Year",
        source=ChunkSource(
            document_id=DOCUMENT_ID,
            source_type="standalone_financial_text",
            page_numbers=[4],
            source_text_index=100,
            source_ref="#/texts/100",
        ),
        needs_review=True,
        review_reasons=[
            "Standalone financial text requires verification."
        ],
    )

    return ChunkedDocument(
        document_id=DOCUMENT_ID,
        source_schema_name="FinSightNormalizedDocument",
        source_version="1.12.0",
        chunk_count=2,
        chunks=[
            table_chunk,
            review_chunk,
        ],
    )


@pytest.fixture
def fake_service():
    return FakeEmbeddingService()


# =========================================================
# EMBEDDING GENERATION
# =========================================================

def test_generates_one_vector_per_chunk(
    chunked_document,
    fake_service,
):
    artifact = generate_document_embeddings(
        chunked_document,
        fake_service,
    )

    assert artifact.embeddings.shape == (2, 384)

    assert artifact.embeddings.dtype == np.float32

    assert len(artifact.chunk_ids) == 2

    assert artifact.chunk_ids == [
        "chunk-001",
        "chunk-002",
    ]


def test_all_chunk_contents_are_embedded(
    chunked_document,
    fake_service,
):
    generate_document_embeddings(
        chunked_document,
        fake_service,
    )

    assert fake_service.received_texts == [
        chunk.content
        for chunk in chunked_document.chunks
    ]


def test_review_chunks_are_not_discarded(
    chunked_document,
    fake_service,
):
    artifact = generate_document_embeddings(
        chunked_document,
        fake_service,
    )

    records = json.loads(
        artifact.records_json
    )

    assert len(records) == 2

    assert records[1]["needs_review"] is True

    assert artifact.manifest["review_chunk_count"] == 1


def test_chunk_metadata_and_provenance_are_preserved(
    chunked_document,
    fake_service,
):
    artifact = generate_document_embeddings(
        chunked_document,
        fake_service,
    )

    records = json.loads(
        artifact.records_json
    )

    assert records[0]["source"]["table_index"] == 1

    assert records[0]["source"]["row_index"] == 10

    assert records[0]["source"]["provenance"][
        "reconstructed_source_rows"
    ] == [10]

    assert records[1]["source"]["source_text_index"] == 100


# =========================================================
# VECTOR VALIDATION
# =========================================================

def test_non_finite_vectors_are_rejected(
    chunked_document,
):
    output = np.full(
        (2, 384),
        np.nan,
        dtype=np.float32,
    )

    service = FakeEmbeddingService(
        output=output
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        generate_document_embeddings(
            chunked_document,
            service,
        )


def test_wrong_vector_shape_is_rejected(
    chunked_document,
):
    output = np.zeros(
        (1, 384),
        dtype=np.float32,
    )

    output[0, 0] = 1.0

    service = FakeEmbeddingService(
        output=output
    )

    with pytest.raises(
        ValueError,
        match="Unexpected embedding shape",
    ):
        generate_document_embeddings(
            chunked_document,
            service,
        )


def test_non_normalized_vectors_are_rejected(
    chunked_document,
):
    output = np.ones(
        (2, 384),
        dtype=np.float32,
    )

    service = FakeEmbeddingService(
        output=output
    )

    with pytest.raises(
        ValueError,
        match="not unit-normalized",
    ):
        generate_document_embeddings(
            chunked_document,
            service,
        )


def test_empty_document_is_rejected():
    document = ChunkedDocument(
        document_id=DOCUMENT_ID,
        source_schema_name="FinSightNormalizedDocument",
        chunk_count=0,
        chunks=[],
    )

    service = FakeEmbeddingService()

    with pytest.raises(
        ValueError,
        match="without chunks",
    ):
        generate_document_embeddings(
            document,
            service,
        )


# =========================================================
# PERSISTENCE AND ROUND-TRIP
# =========================================================

def test_embedding_artifact_round_trip(
    tmp_path,
    chunked_document,
    fake_service,
):
    artifact = generate_document_embeddings(
        chunked_document,
        fake_service,
    )

    output_path = (
        tmp_path / "test_embeddings.npz"
    )

    save_embedding_artifact(
        artifact,
        output_path,
    )

    assert output_path.exists()

    inspection = inspect_embedding_artifact(
        output_path
    )

    assert inspection["vector_shape"] == (2, 384)

    assert inspection["chunk_ids"] == [
        "chunk-001",
        "chunk-002",
    ]

    assert inspection["manifest"]["chunk_count"] == 2

    assert inspection["records"][0]["content"] == (
        chunked_document.chunks[0].content
    )


def test_saved_vectors_are_normalized(
    tmp_path,
    chunked_document,
    fake_service,
):
    artifact = generate_document_embeddings(
        chunked_document,
        fake_service,
    )

    output_path = tmp_path / "embeddings.npz"

    save_embedding_artifact(
        artifact,
        output_path,
    )

    with np.load(
        output_path,
        allow_pickle=False,
    ) as data:

        vectors = data["embeddings"]

    norms = np.linalg.norm(
        vectors,
        axis=1,
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5,
    )


# =========================================================
# CHUNKED DOCUMENT LOADING
# =========================================================

def test_load_chunked_document(
    tmp_path,
    chunked_document,
):
    path = tmp_path / "chunks.json"

    path.write_text(
        chunked_document.model_dump_json(indent=2),
        encoding="utf-8",
    )

    loaded = load_chunked_document(path)

    assert loaded.document_id == DOCUMENT_ID

    assert loaded.chunk_count == 2

    assert loaded.chunks[0].chunk_id == "chunk-001"


def test_invalid_chunked_json_is_rejected(
    tmp_path,
):
    path = tmp_path / "invalid.json"

    path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid chunked-document JSON",
    ):
        load_chunked_document(path)
