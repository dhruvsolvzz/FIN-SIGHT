
from app.core.qdrant_config import COLLECTION_NAME
from app.services.embedding_service import EmbeddingService
from app.services.qdrant_store import QdrantStore
from app.services.retrieval_service import RetrievalService


QUERIES = [
    "retained earnings 1997",
    "What was retained earnings in 1997?",
    "retained earnings balance sheet 1997",
    "beginning of year retained earnings 1997",
]

def main():
    store = QdrantStore()
    embedding_service = EmbeddingService()
    retrieval = RetrievalService(
        store=store,
        embedding_service=embedding_service,
    )

    try:
        for query in QUERIES:
            print("\n" + "=" * 80)
            print(f"QUERY: {query}")
            print("=" * 80)

            results = retrieval.search(
                query=query,
                top_k=10,
                include_review=True,
            )

            for rank, result in enumerate(results, start=1):
                print(
                    f"\nRank: {rank} | Score: {result.score:.4f}"
                )
                print(f"Table: {result.table_label}")
                print(f"Table index: {result.table_index}")
                print(f"Row: {result.row_index}")
                print(f"Content: {result.content}")

    finally:
        store.close()


if __name__ == "__main__":
    main()
