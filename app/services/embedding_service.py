
from collections.abc import Callable, Sequence
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray


MODEL_NAME = "BAAI/bge-small-en-v1.5"

EXPECTED_DIMENSION = 384

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


class EmbeddingService:
    """
    Production-oriented embedding service for FinSight.

    Responsibilities:
    - Lazy-load the embedding model.
    - Generate passage embeddings.
    - Generate query embeddings.
    - Batch inference.
    - Normalize vectors.
    - Validate dimensions and numerical values.

    Does not:
    - Store vectors in Qdrant.
    - Modify original financial chunks.
    - Perform retrieval or ranking.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "cpu",
        batch_size: int = 32,
        expected_dimension: int = EXPECTED_DIMENSION,
        model_loader: Callable[[str, str], Any] | None = None,
    ) -> None:

        if not model_name.strip():
            raise ValueError(
                "Model name cannot be empty."
            )

        if not device.strip():
            raise ValueError(
                "Device cannot be empty."
            )

        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError(
                "Batch size must be a positive integer."
            )

        if (
            not isinstance(expected_dimension, int)
            or isinstance(expected_dimension, bool)
            or expected_dimension <= 0
        ):
            raise ValueError(
                "Expected dimension must be a positive integer."
            )

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.expected_dimension = expected_dimension

        # Optional dependency injection for testing.
        self._model_loader = model_loader

        # Model is not loaded during service initialization.
        self._model = None
        self._embedding_dimension: int | None = None

        # Prevent concurrent model initialization.
        self._load_lock = Lock()

    # =====================================================
    # MODEL LOADING
    # =====================================================

    def _load_model(self) -> Any:
        """
        Load the model only when the first embedding is requested.

        This avoids downloading or initializing the model merely
        because a service module was imported.
        """

        if self._model is not None:
            return self._model

        with self._load_lock:

            # Another thread may have loaded it while we waited.
            if self._model is not None:
                return self._model

            if self._model_loader is not None:

                model = self._model_loader(
                    self.model_name,
                    self.device,
                )

            else:

                try:
                    from sentence_transformers import (
                        SentenceTransformer,
                    )

                except ImportError as exc:

                    raise RuntimeError(
                        "sentence-transformers is required. "
                        "Install it using: "
                        "python -m pip install sentence-transformers"
                    ) from exc

                model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )

            dimension = model.get_embedding_dimension()

            if (
                not isinstance(dimension, int)
                or dimension <= 0
            ):
                raise RuntimeError(
                    f"Model returned an invalid embedding "
                    f"dimension: {dimension}"
                )

            if dimension != self.expected_dimension:

                raise RuntimeError(
                    f"Unexpected embedding dimension. "
                    f"Expected {self.expected_dimension}, "
                    f"received {dimension}."
                )

            # Assign only after successful validation.
            self._embedding_dimension = dimension
            self._model = model

            return self._model

    @property
    def embedding_dimension(self) -> int:
        """Return the loaded model's vector dimension."""

        self._load_model()

        assert self._embedding_dimension is not None

        return self._embedding_dimension

    # =====================================================
    # INPUT VALIDATION
    # =====================================================

    @staticmethod
    def _validate_texts(
        texts: Sequence[str],
    ) -> list[str]:
        """
        Validate and prepare input strings.

        Empty batches, empty strings and invalid input types
        are rejected before model inference.
        """

        if isinstance(texts, str):
            raise TypeError(
                "Expected a sequence of strings, not a single string."
            )

        if not isinstance(texts, Sequence):
            raise TypeError(
                "Texts must be a list or tuple of strings."
            )

        if len(texts) == 0:
            raise ValueError(
                "Cannot generate embeddings for an empty batch."
            )

        prepared = []

        for index, text in enumerate(texts):

            if not isinstance(text, str):

                raise TypeError(
                    f"Input at index {index} must be a string."
                )

            text = text.strip()

            if not text:

                raise ValueError(
                    f"Input at index {index} is empty."
                )

            prepared.append(text)

        return prepared

    # =====================================================
    # VECTOR VALIDATION
    # =====================================================

    def _validate_embeddings(
        self,
        embeddings: Any,
        expected_count: int,
    ) -> NDArray[np.float32]:
        """
        Validate model output before returning vectors.

        Expected:
        - Shape: (number_of_texts, 384)
        - dtype: float32
        - No NaN or infinite values
        - Unit-normalized vectors
        """

        try:

            vectors = np.asarray(
                embeddings,
                dtype=np.float32,
            )

        except (TypeError, ValueError) as exc:

            raise ValueError(
                "Model returned embeddings that cannot "
                "be converted to float32."
            ) from exc

        if (
            vectors.ndim == 1
            and expected_count == 1
        ):
            vectors = vectors.reshape(1, -1)

        expected_shape = (
            expected_count,
            self.expected_dimension,
        )

        if vectors.shape != expected_shape:

            raise ValueError(
                f"Invalid embedding shape. "
                f"Expected {expected_shape}, "
                f"received {vectors.shape}."
            )

        if not np.isfinite(vectors).all():

            raise ValueError(
                "Embeddings contain NaN or infinite values."
            )

        norms = np.linalg.norm(
            vectors,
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

        return vectors

    # =====================================================
    # INTERNAL ENCODING
    # =====================================================

    def _encode_texts(
        self,
        texts: list[str],
    ) -> NDArray[np.float32]:
        """
        Encode a batch of texts.

        Sentence Transformers handles internal batching.
        """

        model = self._load_model()

        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return self._validate_embeddings(
            embeddings=embeddings,
            expected_count=len(texts),
        )

    # =====================================================
    # PASSAGE EMBEDDINGS
    # =====================================================

    def encode_passages(
        self,
        passages: Sequence[str],
    ) -> NDArray[np.float32]:
        """
        Generate embeddings for document passages.

        Financial chunks are passed without a query instruction.
        """

        prepared = self._validate_texts(
            passages
        )

        return self._encode_texts(
            prepared
        )

    # =====================================================
    # QUERY EMBEDDINGS
    # =====================================================

    def encode_queries(
        self,
        queries: Sequence[str],
        add_instruction: bool = True,
    ) -> NDArray[np.float32]:
        """
        Generate embeddings for user queries.

        BGE recommends an instruction for short-query-to-passage
        retrieval. It is configurable for future evaluation.
        """

        prepared = self._validate_texts(
            queries
        )

        if add_instruction:

            prepared = [
                f"{QUERY_INSTRUCTION}{query}"
                for query in prepared
            ]

        return self._encode_texts(
            prepared
        )
