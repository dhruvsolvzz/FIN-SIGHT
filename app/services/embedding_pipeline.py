
import argparse
import json

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.schemas.chunk import ChunkedDocument
from app.services.embedding_service import EmbeddingService


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKED_DIR = PROJECT_ROOT / "data" / "chunked"
EMBEDDED_DIR = PROJECT_ROOT / "data" / "embedded"

DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True)
class EmbeddingArtifact:
    """Vectors and metadata belonging to one embedded document."""

    embeddings: NDArray[np.float32]
    chunk_ids: list[str]
    records_json: str
    manifest: dict[str, Any]


# =========================================================
# INPUT LOADING
# =========================================================

def load_chunked_document(path: Path) -> ChunkedDocument:
    """Load and validate a serialized ChunkedDocument."""

    if not path.exists():
        raise FileNotFoundError(
            f"Chunked document not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            raw_document = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid chunked-document JSON: {path}"
        ) from exc

    document = ChunkedDocument.model_validate(
        raw_document
    )

    if document.chunk_count != len(document.chunks):
        raise ValueError(
            "Declared chunk count does not match actual chunks."
        )

    if not document.chunks:
        raise ValueError(
            "Cannot embed a document without chunks."
        )

    chunk_ids = [
        chunk.chunk_id for chunk in document.chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs found."
        )

    return document


# =========================================================
# EMBEDDING GENERATION
# =========================================================

def generate_document_embeddings(
    document: ChunkedDocument,
    embedding_service: EmbeddingService,
) -> EmbeddingArtifact:
    """
    Generate embeddings for every chunk in a document.

    Original chunk metadata is preserved independently
    from the generated vector matrix.
    """

    if not document.chunks:
        raise ValueError(
            "Cannot embed a document without chunks."
        )

    chunk_ids = [
        chunk.chunk_id
        for chunk in document.chunks
    ]

    contents = [
        chunk.content
        for chunk in document.chunks
    ]

    # Include review-marked chunks without merging them
    # with any other financial records.
    embeddings = embedding_service.encode_passages(
        contents
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        document.chunk_count,
        embedding_service.embedding_dimension,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Unexpected embedding shape. "
            f"Expected {expected_shape}, "
            f"received {embeddings.shape}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Generated embeddings contain non-finite values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        rtol=1e-4,
        atol=1e-4,
    ):
        raise ValueError(
            "Generated embeddings are not unit-normalized."
        )

    # Keep all structured financial metadata.
    records = [
        chunk.model_dump(mode="json")
        for chunk in document.chunks
    ]

    records_json = json.dumps(
        records,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    manifest = {
        "schema_name": "FinSightEmbeddingArtifact",
        "document_id": document.document_id,
        "source_schema_name": document.source_schema_name,
        "source_version": document.source_version,
        "chunk_count": document.chunk_count,
        "model_name": embedding_service.model_name,
        "embedding_dimension": embedding_service.embedding_dimension,
        "vector_dtype": "float32",
        "normalized": True,
        "distance_metric": "Cosine",
        "passage_instruction": None,
        "batch_size": embedding_service.batch_size,
        "review_chunk_count": sum(
            chunk.needs_review
            for chunk in document.chunks
        ),
    }

    return EmbeddingArtifact(
        embeddings=embeddings,
        chunk_ids=chunk_ids,
        records_json=records_json,
        manifest=manifest,
    )


# =========================================================
# ATOMIC PERSISTENCE
# =========================================================

def save_embedding_artifact(
    artifact: EmbeddingArtifact,
    output_path: Path,
) -> None:
    """
    Save embeddings and metadata into one compressed NPZ file.

    Uses Unicode arrays rather than Python objects, allowing
    the artifact to be loaded with allow_pickle=False.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    try:
        with temporary_path.open("wb") as file:

            np.savez_compressed(
                file,
                embeddings=artifact.embeddings,
                chunk_ids=np.asarray(
                    artifact.chunk_ids,
                    dtype=np.str_,
                ),
                records_json=np.asarray(
                    artifact.records_json,
                    dtype=np.str_,
                ),
                manifest_json=np.asarray(
                    json.dumps(
                        artifact.manifest,
                        ensure_ascii=False,
                    ),
                    dtype=np.str_,
                ),
            )

        # Atomic replacement on the same filesystem.
        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


# =========================================================
# ARTIFACT INSPECTION
# =========================================================

def inspect_embedding_artifact(
    artifact_path: Path,
) -> dict[str, Any]:
    """Load and validate an existing embedding artifact."""

    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Embedding artifact not found: {artifact_path}"
        )

    with np.load(
        artifact_path,
        allow_pickle=False,
    ) as data:

        embeddings = data["embeddings"]
        chunk_ids = data["chunk_ids"].tolist()

        records = json.loads(
            str(data["records_json"].item())
        )

        manifest = json.loads(
            str(data["manifest_json"].item())
        )

    if embeddings.ndim != 2:
        raise ValueError(
            "Stored embeddings must be a two-dimensional matrix."
        )

    if embeddings.shape[0] != len(chunk_ids):
        raise ValueError(
            "Vector count does not match chunk ID count."
        )

    if embeddings.shape[0] != len(records):
        raise ValueError(
            "Vector count does not match metadata count."
        )

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs found in embedding artifact."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Stored embeddings contain non-finite values."
        )

    if manifest["chunk_count"] != len(chunk_ids):
        raise ValueError(
            "Manifest chunk count does not match artifact."
        )

    return {
        "manifest": manifest,
        "vector_shape": embeddings.shape,
        "chunk_ids": chunk_ids,
        "records": records,
    }


# =========================================================
# CLI
# =========================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="FinSight document embedding pipeline."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input chunked-document JSON.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output NPZ artifact path.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    # -----------------------------------------------------
    # Resolve input file.
    # -----------------------------------------------------

    if args.input:

        input_path = args.input

    else:

        files = sorted(
            CHUNKED_DIR.glob("*_chunks.json")
        )

        if len(files) != 1:
            raise RuntimeError(
                "Expected exactly one chunked JSON file. "
                "Use --input to specify one."
            )

        input_path = files[0]

    document = load_chunked_document(
        input_path
    )

    # -----------------------------------------------------
    # Initialize embedding service.
    # -----------------------------------------------------

    embedding_service = EmbeddingService(
        device=args.device,
        batch_size=args.batch_size,
    )

    print("=" * 65)
    print("FINSIGHT DOCUMENT EMBEDDING")
    print("=" * 65)

    print("Loading model and generating vectors...")

    artifact = generate_document_embeddings(
        document,
        embedding_service,
    )

    # -----------------------------------------------------
    # Save artifact.
    # -----------------------------------------------------

    output_path = args.output or (
        EMBEDDED_DIR
        / f"{document.document_id}_embeddings.npz"
    )

    save_embedding_artifact(
        artifact,
        output_path,
    )

    # -----------------------------------------------------
    # Verify saved artifact.
    # -----------------------------------------------------

    inspection = inspect_embedding_artifact(
        output_path
    )

    manifest = inspection["manifest"]

    print(f"Document ID:       {manifest['document_id']}")
    print(f"Model:             {manifest['model_name']}")
    print(f"Chunks embedded:   {manifest['chunk_count']}")
    print(f"Review chunks:     {manifest['review_chunk_count']}")
    print(f"Vector dimension:  {manifest['embedding_dimension']}")
    print(f"Vector shape:      {inspection['vector_shape']}")
    print(f"Vector dtype:      {manifest['vector_dtype']}")
    print(f"Normalized:        {manifest['normalized']}")
    print(f"Output:            {output_path}")

    print("=" * 65)
    print("EMBEDDING PIPELINE VALIDATION PASSED")


if __name__ == "__main__":
    main()
