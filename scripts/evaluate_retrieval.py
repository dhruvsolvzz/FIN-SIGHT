
import json
import math

from pathlib import Path
from statistics import mean

from app.services.embedding_service import EmbeddingService
from app.services.qdrant_store import QdrantStore
from app.services.retrieval_service import RetrievalService


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVALUATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_golden.json"
)

DOCUMENT_ID = "25ad5689-6cd4-4fea-ba66-61f7596197ea"

TOP_K = 5


def load_evaluation_dataset():
    if not EVALUATION_PATH.exists():
        raise FileNotFoundError(EVALUATION_PATH)

    with EVALUATION_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a nonempty list.")

    return dataset


def calculate_metrics(results, relevant_sources, k=5):
    """
    Calculate binary relevance metrics.

    A retrieved chunk is relevant when its
    (table_index, row_index) pair is in the gold set.
    """

    if not relevant_sources:
        raise ValueError("Gold relevant sources cannot be empty.")

    gold = {
        (int(source[0]), int(source[1]))
        for source in relevant_sources
    }

    ranked_sources = [
        (result.table_index, result.row_index)
        for result in results[:k]
    ]

    relevance = [
        1 if source in gold else 0
        for source in ranked_sources
    ]

    hits = sum(relevance)

    recall = hits / len(gold)

    precision = hits / k

    reciprocal_rank = 0.0

    for rank, relevant in enumerate(relevance, start=1):
        if relevant:
            reciprocal_rank = 1 / rank
            break

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, relevant in enumerate(relevance, start=1)
        if relevant
    )

    ideal_relevance = [
        1
    ] * min(len(gold), k)

    ideal_dcg = sum(
        1 / math.log2(rank + 1)
        for rank, _ in enumerate(ideal_relevance, start=1)
    )

    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "ndcg": ndcg,
        "hits": hits,
        "gold_count": len(gold),
        "ranked_sources": ranked_sources,
    }


def main():
    dataset = load_evaluation_dataset()

    embedding_service = EmbeddingService(
        device="cpu",
        batch_size=32,
    )

    evaluation_results = []

    with QdrantStore() as store:

        retrieval = RetrievalService(
            store=store,
            embedding_service=embedding_service,
        )

        for case in dataset:

            query = case["question"]
            filters = case.get("filters", {})

            print("\n" + "=" * 65)
            print(case["id"], query)
            print("=" * 65)

            results = retrieval.search(
                query=query,
                top_k=TOP_K,
                document_id=DOCUMENT_ID,
                **filters,
            )

            metrics = calculate_metrics(
                results=results,
                relevant_sources=case["relevant_sources"],
                k=TOP_K,
            )

            evaluation_results.append(metrics)

            print("Gold:", case["relevant_sources"])
            print("Retrieved:", metrics["ranked_sources"])
            print(f"Precision@5: {metrics['precision']:.4f}")
            print(f"Recall@5:    {metrics['recall']:.4f}")
            print(f"MRR:         {metrics['mrr']:.4f}")
            print(f"nDCG@5:      {metrics['ndcg']:.4f}")

    print("\n" + "=" * 65)
    print("FINSIGHT RETRIEVAL EVALUATION SUMMARY")
    print("=" * 65)

    print("Queries evaluated:", len(evaluation_results))

    for metric in (
        "precision",
        "recall",
        "mrr",
        "ndcg",
    ):
        print(
            f"Mean {metric}: "
            f"{mean(result[metric] for result in evaluation_results):.4f}"
        )

    print("=" * 65)


if __name__ == "__main__":
    main()
