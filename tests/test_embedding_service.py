
import numpy as np
import pytest

from app.services.embedding_service import (
    EmbeddingService,
    QUERY_INSTRUCTION,
    EXPECTED_DIMENSION,
)


# =====================================================
# FAKE MODEL
# =====================================================

class FakeSentenceTransformer:
    """Lightweight model substitute for unit testing."""

    def __init__(
        self,
        dimension: int = EXPECTED_DIMENSION,
        invalid_output: bool = False,
    ):
        self.dimension = dimension
        self.invalid_output = invalid_output

        self.last_inputs = None
        self.last_kwargs = None
        self.call_count = 0

    def get_embedding_dimension(self):
        return self.dimension

    def encode(
        self,
        sentences,
        **kwargs,
    ):
        self.call_count += 1

        self.last_inputs = list(sentences)
        self.last_kwargs = kwargs

        vectors = np.zeros(
            (len(sentences), self.dimension),
            dtype=np.float32,
        )

        if self.invalid_output:
            vectors[:] = np.nan
            return vectors

        # Create deterministic unit vectors.
        for index in range(len(sentences)):
            vectors[index, index % self.dimension] = 1.0

        return vectors


# =====================================================
# FIXTURE
# =====================================================

@pytest.fixture
def fake_service():

    fake_model = FakeSentenceTransformer()

    loader_calls = []

    def loader(model_name, device):
        loader_calls.append((model_name, device))
        return fake_model

    service = EmbeddingService(
        model_name="fake-bge-model",
        device="cpu",
        batch_size=8,
        expected_dimension=384,
        model_loader=loader,
    )

    return service, fake_model, loader_calls


# =====================================================
# LAZY LOADING
# =====================================================

def test_model_is_not_loaded_during_initialization(
    fake_service,
):
    service, fake_model, loader_calls = fake_service

    assert service._model is None
    assert loader_calls == []


def test_model_is_loaded_only_once(
    fake_service,
):
    service, fake_model, loader_calls = fake_service

    service.encode_passages(["Financial report"])

    service.encode_passages(["Balance sheet"])

    assert len(loader_calls) == 1

    assert fake_model.call_count == 2


# =====================================================
# PASSAGE EMBEDDINGS
# =====================================================

def test_passage_embeddings_have_expected_shape(
    fake_service,
):
    service, _, _ = fake_service

    vectors = service.encode_passages(
        [
            "Total assets were 27 million.",
            "Total liabilities were 24 million.",
        ]
    )

    assert vectors.shape == (2, 384)

    assert vectors.dtype == np.float32

    assert np.isfinite(vectors).all()


def test_passages_are_not_given_query_instruction(
    fake_service,
):
    service, fake_model, _ = fake_service

    passage = "Total assets were 27 million."

    service.encode_passages([passage])

    assert fake_model.last_inputs == [passage]


# =====================================================
# QUERY EMBEDDINGS
# =====================================================

def test_query_instruction_is_applied(
    fake_service,
):
    service, fake_model, _ = fake_service

    query = "What were total assets in 1997?"

    service.encode_queries([query])

    assert fake_model.last_inputs == [
        f"{QUERY_INSTRUCTION}{query}"
    ]


def test_query_instruction_can_be_disabled(
    fake_service,
):
    service, fake_model, _ = fake_service

    query = "Total assets in 1997"

    service.encode_queries(
        [query],
        add_instruction=False,
    )

    assert fake_model.last_inputs == [query]


# =====================================================
# NORMALIZATION
# =====================================================

def test_embeddings_are_unit_normalized(
    fake_service,
):
    service, _, _ = fake_service

    vectors = service.encode_passages(
        ["First passage", "Second passage"]
    )

    norms = np.linalg.norm(
        vectors,
        axis=1,
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5,
    )


# =====================================================
# INPUT VALIDATION
# =====================================================

def test_empty_batch_is_rejected(
    fake_service,
):
    service, _, _ = fake_service

    with pytest.raises(ValueError):
        service.encode_passages([])


def test_single_string_is_rejected(
    fake_service,
):
    service, _, _ = fake_service

    with pytest.raises(TypeError):
        service.encode_passages("Financial report")


def test_empty_text_is_rejected(
    fake_service,
):
    service, _, _ = fake_service

    with pytest.raises(ValueError):
        service.encode_passages(["   "])


def test_non_string_input_is_rejected(
    fake_service,
):
    service, _, _ = fake_service

    with pytest.raises(TypeError):
        service.encode_passages(
            ["Valid text", 123]
        )


# =====================================================
# MODEL AND VECTOR VALIDATION
# =====================================================

def test_wrong_model_dimension_is_rejected():

    fake_model = FakeSentenceTransformer(
        dimension=768
    )

    service = EmbeddingService(
        expected_dimension=384,
        model_loader=lambda name, device: fake_model,
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected embedding dimension",
    ):
        service.encode_passages(["Financial text"])


def test_non_finite_vectors_are_rejected():

    fake_model = FakeSentenceTransformer(
        invalid_output=True
    )

    service = EmbeddingService(
        model_loader=lambda name, device: fake_model,
    )

    with pytest.raises(
        ValueError,
        match="NaN or infinite",
    ):
        service.encode_passages(["Financial text"])


def test_embedding_dimension_property(
    fake_service,
):
    service, _, _ = fake_service

    assert service.embedding_dimension == 384
