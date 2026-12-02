
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
)

from app.core.qdrant_config import (
    COLLECTION_NAME,
    QDRANT_STORAGE_PATH,
    VECTOR_SIZE,
)


class QdrantStore:
    """
    Persistent local Qdrant storage for FinSight.

    Responsibilities:
    - Initialize Qdrant client.
    - Create collections.
    - Validate collection configuration.
    - Retrieve collection information.
    - Manage client lifecycle.
    """

    def __init__(
        self,
        storage_path: Path | str = QDRANT_STORAGE_PATH,
        collection_name: str = COLLECTION_NAME,
        vector_size: int = VECTOR_SIZE,
        client: QdrantClient | None = None,
    ) -> None:

        if not isinstance(collection_name, str) or not collection_name.strip():
            raise ValueError(
                "Collection name cannot be empty."
            )

        if (
            not isinstance(vector_size, int)
            or isinstance(vector_size, bool)
            or vector_size <= 0
        ):
            raise ValueError(
                "Vector size must be a positive integer."
            )

        self.collection_name = collection_name
        self.vector_size = vector_size
        self.storage_path = storage_path

        self._owns_client = client is None
        self._closed = False

        if client is not None:
            self.client = client

        else:
            if str(storage_path) != ":memory:":
                Path(storage_path).mkdir(
                    parents=True,
                    exist_ok=True,
                )

            self.client = QdrantClient(
                path=str(storage_path)
            )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "Qdrant store is already closed."
            )

    # =====================================================
    # COLLECTION MANAGEMENT
    # =====================================================

    def ensure_collection(self) -> bool:
        """
        Create collection if missing.

        Returns:
            True if newly created.
            False if compatible collection already exists.
        """

        self._ensure_open()

        exists = self.client.collection_exists(
            collection_name=self.collection_name
        )

        if exists:
            self._validate_collection()
            return False

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.vector_size,
                distance=Distance.COSINE,
            ),
        )

        self._validate_collection()

        return True

    def _validate_collection(self) -> None:
        """Validate vector dimension and distance metric."""

        info = self.client.get_collection(
            collection_name=self.collection_name
        )

        vectors = info.config.params.vectors

        # FinSight currently uses one unnamed dense vector.
        if isinstance(vectors, Mapping):
            raise RuntimeError(
                "Expected a single unnamed dense vector."
            )

        if vectors.size != self.vector_size:
            raise RuntimeError(
                f"Collection dimension mismatch. "
                f"Expected {self.vector_size}, "
                f"received {vectors.size}."
            )

        if vectors.distance != Distance.COSINE:
            raise RuntimeError(
                f"Collection distance mismatch. "
                f"Expected COSINE, "
                f"received {vectors.distance}."
            )

    # =====================================================
    # COLLECTION INFORMATION
    # =====================================================

    def get_collection_info(self) -> Any:
        """Return collection metadata and configuration."""

        self._ensure_open()

        if not self.client.collection_exists(
            collection_name=self.collection_name
        ):
            raise ValueError(
                f"Collection does not exist: "
                f"{self.collection_name}"
            )

        return self.client.get_collection(
            collection_name=self.collection_name
        )

    # =====================================================
    # CLIENT LIFECYCLE
    # =====================================================

    def close(self) -> None:
        """Close the client if this store owns it."""

        if self._closed:
            return

        if self._owns_client:
            self.client.close()

        self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()
