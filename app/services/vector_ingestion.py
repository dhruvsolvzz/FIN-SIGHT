
import argparse
import copy
import json
import math

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from qdrant_client.models import PointStruct

from app.core.qdrant_config import (
    COLLECTION_NAME,
    QDRANT_STORAGE_PATH,
    VECTOR_SIZE,
)
from app.services.embedding_service import MODEL_NAME
from app.services.qdrant_store import QdrantStore


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDED_DIR = PROJECT_ROOT / "data" / "embedded"

DEFAULT_BATCH_SIZE = 32


# =========================================================
# DATA MODELS
# =========================================================

@dataclass(frozen=True)
class LoadedEmbeddingArtifact:
    embeddings: NDArray[np.float32]
    chunk_ids: list[str]
    records: list[dict[str, Any]]
    manifest: dict[str, Any]


@dataclass(frozen=True)
class IngestionReport:
    document_id: str
    collection_name: str
    points_uploaded: int
    batches_uploaded: int
    points_verified: int
    collection_point_count: int
    collection_created: bool


# =========================================================
# ARTIFACT LOADING
# =========================================================

def load_embedding_artifact(
    artifact_path: Path,
) -> LoadedEmbeddingArtifact:
    """
    Load the NPZ embedding artifact without enabling pickle.

    The artifact contains:
    - embeddings
    - chunk_ids
    - records_json
    - manifest_json
    """

    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Embedding artifact not found: {artifact_path}"
        )

    required_keys = {
        "embeddings",
        "chunk_ids",
        "records_json",
        "manifest_json",
    }

    try:
        with np.load(
            artifact_path,
            allow_pickle=False,
        ) as data:

            missing_keys = (
                required_keys - set(data.files)
            )

            if missing_keys:
                raise ValueError(
                    f"Embedding artifact is missing keys: "
                    f"{sorted(missing_keys)}"
                )

            embeddings = np.array(
                data["embeddings"],
                copy=True,
            )

            chunk_ids = data["chunk_ids"].tolist()

            records_json = str(
                data["records_json"].item()
            )

            manifest_json = str(
                data["manifest_json"].item()
            )

    except (OSError, ValueError, KeyError) as exc:

        if isinstance(exc, ValueError) and (
            "missing keys" in str(exc)
        ):
            raise

        raise ValueError(
            f"Unable to read embedding artifact: {artifact_path}"
        ) from exc

    try:
        records = json.loads(records_json)
        manifest = json.loads(manifest_json)

    except json.JSONDecodeError as exc:
        raise ValueError(
            "Embedding artifact contains invalid JSON metadata."
        ) from exc

    if not isinstance(records, list):
        raise ValueError(
            "Artifact records must be a JSON list."
        )

    if not isinstance(manifest, dict):
        raise ValueError(
            "Artifact manifest must be a JSON object."
        )

    if not all(
        isinstance(record, dict)
        for record in records
    ):
        raise ValueError(
            "Every artifact record must be a JSON object."
        )

    return LoadedEmbeddingArtifact(
        embeddings=embeddings,
        chunk_ids=chunk_ids,
        records=records,
        manifest=manifest,
    )


# =========================================================
# ARTIFACT VALIDATION
# =========================================================

def validate_embedding_artifact(
    artifact: LoadedEmbeddingArtifact,
    vector_size: int = VECTOR_SIZE,
) -> None:
    """
    Validate vectors, IDs, records and model configuration
    before writing anything to Qdrant.
    """

    manifest = artifact.manifest
    embeddings = artifact.embeddings

    # -----------------------------------------------------
    # Manifest validation
    # -----------------------------------------------------

    if manifest.get("schema_name") != (
        "FinSightEmbeddingArtifact"
    ):
        raise ValueError(
            "Unsupported embedding artifact schema."
        )

    document_id = manifest.get("document_id")

    if not isinstance(document_id, str) or not document_id:
        raise ValueError(
            "Artifact document ID is missing."
        )

    if manifest.get("model_name") != MODEL_NAME:
        raise ValueError(
            f"Embedding model mismatch. "
            f"Expected {MODEL_NAME}, "
            f"received {manifest.get('model_name')}."
        )

    if manifest.get("embedding_dimension") != vector_size:
        raise ValueError(
            f"Artifact dimension mismatch. "
            f"Expected {vector_size}, "
            f"received {manifest.get('embedding_dimension')}."
        )

    if manifest.get("normalized") is not True:
        raise ValueError(
            "Artifact vectors must be normalized."
        )

    if str(
        manifest.get("distance_metric", "")
    ).casefold() != "cosine":
        raise ValueError(
            "Artifact distance metric must be Cosine."
        )

    # -----------------------------------------------------
    # Vector validation
    # -----------------------------------------------------

    if embeddings.ndim != 2:
        raise ValueError(
            "Embeddings must be a two-dimensional matrix."
        )

    if embeddings.dtype != np.float32:
        raise ValueError(
            f"Expected float32 vectors, "
            f"received {embeddings.dtype}."
        )

    expected_shape = (
        len(artifact.chunk_ids),
        vector_size,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Invalid embedding shape. "
            f"Expected {expected_shape}, "
            f"received {embeddings.shape}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain NaN or infinite values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.all(norms > 0):
        raise ValueError(
            "Embeddings contain zero-length vectors."
        )

    if not np.allclose(
        norms,
        1.0,
        rtol=1e-4,
        atol=1e-4,
    ):
        raise ValueError(
            "Embeddings are not unit-normalized."
        )

    # -----------------------------------------------------
    # Record and ID validation
    # -----------------------------------------------------

    expected_count = manifest.get("chunk_count")

    if expected_count != len(artifact.chunk_ids):
        raise ValueError(
            "Manifest chunk count does not match chunk IDs."
        )

    if len(artifact.records) != len(artifact.chunk_ids):
        raise ValueError(
            "Record count does not match chunk ID count."
        )

    if len(set(artifact.chunk_ids)) != len(artifact.chunk_ids):
        raise ValueError(
            "Duplicate chunk IDs found in artifact."
        )

    for index, (chunk_id, record) in enumerate(
        zip(artifact.chunk_ids, artifact.records)
    ):

        if not isinstance(chunk_id, str):
            raise ValueError(
                f"Chunk ID at index {index} must be a string."
            )

        try:
            UUID(chunk_id)

        except (ValueError, AttributeError) as exc:
            raise ValueError(
                f"Chunk ID is not a valid UUID: {chunk_id}"
            ) from exc

        if record.get("chunk_id") != chunk_id:
            raise ValueError(
                f"Chunk ID mismatch at index {index}."
            )

        if record.get("document_id") != document_id:
            raise ValueError(
                f"Document ID mismatch at index {index}."
            )

        content = record.get("content")

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Chunk content is empty at index {index}."
            )

        if not isinstance(record.get("source"), dict):
            raise ValueError(
                f"Chunk source metadata is invalid at index {index}."
            )


# =========================================================
# PAYLOAD SANITIZATION
# =========================================================

_OMIT = object()


def sanitize_payload_value(value: Any) -> Any:
    """
    Convert metadata into Qdrant-compatible JSON values.

    None values are omitted. Non-finite floats and unsupported
    Python objects are rejected instead of silently serialized.
    """

    if value is None:
        return _OMIT

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value

    if isinstance(value, int):
        return value

    if isinstance(value, float):

        if not math.isfinite(value):
            raise ValueError(
                "Payload contains a non-finite float."
            )

        return value

    if isinstance(value, dict):

        result = {}

        for key, item in value.items():

            sanitized = sanitize_payload_value(item)

            if sanitized is _OMIT:
                continue

            result[str(key)] = sanitized

        return result

    if isinstance(value, (list, tuple)):

        result = []

        for item in value:

            sanitized = sanitize_payload_value(item)

            if sanitized is _OMIT:
                continue

            result.append(sanitized)

        return result

    raise TypeError(
        f"Unsupported payload value type: {type(value).__name__}"
    )


def build_qdrant_payload(
    record: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """
    Build Qdrant payload from one financial chunk.

    Preserves:
    - Financial content
    - Chunk identity
    - Page and table references
    - Column values
    - Accounting context
    - Normalization history
    - Original raw cells and provenance

    Frequently filtered fields are also exposed at the
    top level for easier Qdrant filtering.
    """

    record_copy = copy.deepcopy(record)

    source = record_copy.get("source") or {}
    table_context = record_copy.get("table_context") or {}

    # Raw cells are stored at payload top level.
    # Avoid duplicating them inside nested row provenance.
    provenance = source.get("provenance")

    if isinstance(provenance, dict):

        row_provenance = provenance.get("row")

        if isinstance(row_provenance, dict):
            row_provenance.pop("raw_cells", None)

    payload = {
        "chunk_id": record_copy["chunk_id"],
        "document_id": record_copy["document_id"],
        "content": record_copy["content"],
        "chunk_type": record_copy["chunk_type"],

        "needs_review": record_copy.get(
            "needs_review",
            False,
        ),

        "review_reasons": record_copy.get(
            "review_reasons",
            [],
        ),

        "source": source,
        "table_context": table_context,

        "raw_label": record_copy.get("raw_label"),
        "normalized_label": record_copy.get("normalized_label"),

        "label_continuation_candidates": record_copy.get(
            "label_continuation_candidates",
            [],
        ),

        "column_values": record_copy.get(
            "column_values",
            [],
        ),

        "normalized_values": record_copy.get(
            "normalized_values",
            {},
        ),

        "normalization": record_copy.get(
            "normalization",
            {},
        ),

        "raw_cells": record_copy.get(
            "raw_cells",
            [],
        ),

        # Model metadata helps prevent confusion between
        # collections populated with different embedding models.
        "embedding_model": manifest["model_name"],
        "embedding_dimension": manifest["embedding_dimension"],

        # Convenient top-level metadata for filters.
        "page_numbers": source.get("page_numbers", []),
        "table_index": source.get("table_index"),
        "row_index": source.get("row_index"),
        "source_type": source.get("source_type"),
        "source_text_index": source.get("source_text_index"),

        "table_label": table_context.get("table_label"),
        "section": table_context.get("section"),
        "parent_label": table_context.get("parent_label"),
    }

    sanitized = sanitize_payload_value(payload)

    if not isinstance(sanitized, dict):
        raise ValueError(
            "Generated Qdrant payload must be a dictionary."
        )

    return sanitized


# =========================================================
# INGESTION RESULT VERIFICATION
# =========================================================

def verify_uploaded_points(
    store: QdrantStore,
    artifact: LoadedEmbeddingArtifact,
) -> int:
    """
    Retrieve every expected ID from Qdrant.

    Verifies that each point exists and its payload still
    references the expected document and chunk.
    """

    expected_ids = artifact.chunk_ids

    retrieved_ids = set()

    batch_size = 128

    for start in range(
        0,
        len(expected_ids),
        batch_size,
    ):

        batch_ids = expected_ids[
            start:start + batch_size
        ]

        points = store.client.retrieve(
            collection_name=store.collection_name,
            ids=batch_ids,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:

            point_id = str(point.id)

            if not point.payload:
                raise RuntimeError(
                    f"Point {point_id} has no payload."
                )

            if point.payload.get("chunk_id") != point_id:
                raise RuntimeError(
                    f"Chunk ID payload mismatch for {point_id}."
                )

            if point.payload.get(
                "document_id"
            ) != artifact.manifest["document_id"]:

                raise RuntimeError(
                    f"Document ID mismatch for point {point_id}."
                )

            retrieved_ids.add(point_id)

    missing_ids = (
        set(expected_ids) - retrieved_ids
    )

    if missing_ids:
        raise RuntimeError(
            f"Qdrant ingestion incomplete. "
            f"Missing {len(missing_ids)} points: "
            f"{sorted(missing_ids)[:5]}"
        )

    return len(retrieved_ids)


# =========================================================
# VECTOR INGESTION
# =========================================================

def ingest_embedding_artifact(
    artifact_path: Path,
    store: QdrantStore,
    batch_size: int = 32,
) -> IngestionReport:
    """
    Ingest an existing embedding artifact into Qdrant.

    Uses deterministic UUID point IDs and Qdrant upsert.
    Re-ingesting the same artifact updates the same points
    rather than creating duplicates.
    """

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError(
            "Batch size must be a positive integer."
        )

    artifact = load_embedding_artifact(
        artifact_path
    )

    validate_embedding_artifact(
        artifact,
        vector_size=store.vector_size,
    )

    collection_created = store.ensure_collection()

    batch_count = 0

    for start in range(
        0,
        len(artifact.chunk_ids),
        batch_size,
    ):

        end = min(
            start + batch_size,
            len(artifact.chunk_ids),
        )

        points = []

        for index in range(start, end):

            chunk_id = artifact.chunk_ids[index]

            record = artifact.records[index]

            vector = artifact.embeddings[index].tolist()

            payload = build_qdrant_payload(
                record,
                artifact.manifest,
            )

            points.append(
                PointStruct(
                    id=chunk_id,
                    vector=vector,
                    payload=payload,
                )
            )

        # Upsert inserts new IDs and replaces existing IDs.
        store.client.upsert(
            collection_name=store.collection_name,
            points=points,
            wait=True,
        )

        batch_count += 1

    # Verify the IDs and payloads after all batches.
    verified_count = verify_uploaded_points(
        store,
        artifact,
    )

    collection_count = store.client.count(
        collection_name=store.collection_name,
        exact=True,
    ).count

    return IngestionReport(
        document_id=artifact.manifest["document_id"],
        collection_name=store.collection_name,
        points_uploaded=len(artifact.chunk_ids),
        batches_uploaded=batch_count,
        points_verified=verified_count,
        collection_point_count=collection_count,
        collection_created=collection_created,
    )


# =========================================================
# CLI
# =========================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="FinSight Qdrant vector ingestion."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to the existing embedding NPZ artifact.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of vectors to upload per batch.",
    )

    if str(QDRANT_STORAGE_PATH) == ":memory:":
        raise RuntimeError(
            "FinSight requires persistent Qdrant storage."
        )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    # -----------------------------------------------------
    # Resolve artifact.
    # -----------------------------------------------------

    if args.input:

        artifact_path = args.input

    else:

        files = sorted(
            EMBEDDED_DIR.glob("*_embeddings.npz")
        )

        if len(files) != 1:

            raise RuntimeError(
                "Expected exactly one embedding artifact. "
                "Use --input to select a file."
            )

        artifact_path = files[0]

    # -----------------------------------------------------
    # Initialize persistent Qdrant.
    # -----------------------------------------------------

    print("=" * 65)
    print("FINSIGHT QDRANT VECTOR INGESTION")
    print("=" * 65)

    print(f"Artifact: {artifact_path}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Storage: {QDRANT_STORAGE_PATH}")

    with QdrantStore(
        storage_path=QDRANT_STORAGE_PATH,
        collection_name=COLLECTION_NAME,
        vector_size=VECTOR_SIZE,
    ) as store:

        report = ingest_embedding_artifact(
            artifact_path=artifact_path,
            store=store,
            batch_size=args.batch_size,
        )

    # -----------------------------------------------------
    # Report.
    # -----------------------------------------------------

    print("-" * 65)

    print(f"Document ID:       {report.document_id}")
    print(f"Points uploaded:   {report.points_uploaded}")
    print(f"Batches uploaded:  {report.batches_uploaded}")
    print(f"Points verified:   {report.points_verified}")
    print(f"Collection points: {report.collection_point_count}")
    print(f"Collection created:{report.collection_created}")

    print("=" * 65)
    print("QDRANT INGESTION VALIDATION PASSED")


if __name__ == "__main__":
    main()
