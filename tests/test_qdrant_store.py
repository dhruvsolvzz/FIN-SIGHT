
import pytest

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
)

from app.services.qdrant_store import QdrantStore


def test_collection_is_created(tmp_path):

    with QdrantStore(
        storage_path=tmp_path,
    ) as store:

        created = store.ensure_collection()

        assert created is True

        assert store.client.collection_exists(
            store.collection_name
        )


def test_collection_has_correct_configuration(tmp_path):

    with QdrantStore(
        storage_path=tmp_path,
    ) as store:

        store.ensure_collection()

        info = store.get_collection_info()

        vectors = info.config.params.vectors

        assert vectors.size == 384

        assert vectors.distance == Distance.COSINE


def test_existing_collection_is_not_recreated(tmp_path):

    with QdrantStore(
        storage_path=tmp_path,
    ) as store:

        first = store.ensure_collection()
        second = store.ensure_collection()

        assert first is True
        assert second is False


def test_wrong_vector_dimension_is_rejected():

    client = QdrantClient(":memory:")

    client.create_collection(
        collection_name="wrong_dimension",
        vectors_config=VectorParams(
            size=128,
            distance=Distance.COSINE,
        ),
    )

    store = QdrantStore(
        collection_name="wrong_dimension",
        vector_size=384,
        client=client,
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="dimension mismatch",
        ):
            store.ensure_collection()

    finally:
        client.close()


def test_wrong_distance_metric_is_rejected():

    client = QdrantClient(":memory:")

    client.create_collection(
        collection_name="wrong_distance",
        vectors_config=VectorParams(
            size=384,
            distance=Distance.DOT,
        ),
    )

    store = QdrantStore(
        collection_name="wrong_distance",
        client=client,
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="distance mismatch",
        ):
            store.ensure_collection()

    finally:
        client.close()


def test_invalid_vector_dimension_is_rejected():

    with pytest.raises(ValueError):
        QdrantStore(vector_size=0)


def test_empty_collection_name_is_rejected():

    with pytest.raises(ValueError):
        QdrantStore(collection_name=" ")


def test_collection_persists_after_reopening(tmp_path):

    with QdrantStore(
        storage_path=tmp_path,
    ) as store:

        store.ensure_collection()

    with QdrantStore(
        storage_path=tmp_path,
    ) as reopened:

        assert reopened.client.collection_exists(
            reopened.collection_name
        )

        info = reopened.get_collection_info()

        assert info.config.params.vectors.size == 384


def test_operations_after_close_are_rejected(tmp_path):

    store = QdrantStore(
        storage_path=tmp_path,
    )

    store.close()

    with pytest.raises(
        RuntimeError,
        match="already closed",
    ):
        store.ensure_collection()
