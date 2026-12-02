
from app.services.embedding_service import EmbeddingService
from app.services.qdrant_store import QdrantStore
from app.services.retrieval_service import RetrievalService


DOCUMENT_ID = "25ad5689-6cd4-4fea-ba66-61f7596197ea"


SEARCH_CASES = [
    {
        "question": "What were the total assets in 1997?",
        "filters": {},
    },
    {
        "question": "What were the total liabilities in 1997?",
        "filters": {},
    },
    {
        "question": (
            "What was retained earnings reported "
            "on the balance sheet for 1997?"
        ),
        "filters": {
            "table_index": 1,
            "section": "EQUITY",
        },
    },
    {
        "question": "What were the incurred losses for the liability program?",
        "filters": {
            "table_index": 3,
            "section": "EXPENSES",
        },
    },
]


def print_result(rank, result):

    print(f"\nRank: {rank}")
    print(f"Score: {result.score:.4f}")
    print(f"Chunk ID: {result.chunk_id}")

    print("\nContent:")
    print(result.content)

    print("\nSource:")
    print(f"Document ID: {result.document_id}")
    print(f"Page: {result.page_numbers}")
    print(f"Table: {result.table_label}")
    print(f"Table Index: {result.table_index}")
    print(f"Row: {result.row_index}")
    print(f"Section: {result.section}")
    print(f"Parent: {result.parent_label}")

    print(f"Needs Review: {result.needs_review}")

    print("-" * 70)


def main():

    embedding_service = EmbeddingService(
        device="cpu",
        batch_size=32,
    )

    with QdrantStore() as store:

        retrieval = RetrievalService(
            store=store,
            embedding_service=embedding_service,
        )

        for search_case in SEARCH_CASES:

            question = search_case["question"]
            filters = search_case["filters"]

            print("\n" + "=" * 70)
            print("QUESTION:", question)
            print("FILTERS:", filters or "None")
            print("=" * 70)

            results = retrieval.search(
                query=question,
                top_k=5,
                document_id=DOCUMENT_ID,
                **filters,
            )

            if not results:
                print("No relevant financial evidence found.")
                continue

            for rank, result in enumerate(results, start=1):
                print_result(rank, result)


if __name__ == "__main__":
    main()
