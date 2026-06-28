import json
from pathlib import Path

from app.embeddings import EmbeddingService
from app.retriever import Retriever
from app.vector_store import VectorStore


DATASET_PATH = Path("experiments/results/evaluation_dataset.json")
OUTPUT_PATH = Path("experiments/results/retriever_metrics.json")

TOP_K_VALUES = [1, 3, 5]


def hit_at_k(
    retrieved_ids: list[int],
    gold_ids: list[int],
    k: int,
) -> int:
    """
    Returns 1 if at least one relevant chunk appears in the top-k results,
    otherwise returns 0.
    """

    return int(
        any(chunk_id in gold_ids for chunk_id in retrieved_ids[:k])
    )


def reciprocal_rank(
    retrieved_ids: list[int],
    gold_ids: list[int],
) -> float:
    """
    Returns the reciprocal rank of the first relevant retrieved chunk.

    If none of the retrieved chunks are relevant, returns 0.0.
    """

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in gold_ids:
            return 1.0 / rank

    return 0.0


def debug(dataset: list[dict], retriever: Retriever) -> None:
    for index, sample in enumerate(dataset[:10], start=1):
        question = sample["question"]
        gold_ids = sample["gold_chunk_ids"]

    results = retriever.search(
        question=question,
        limit=5,
    )

    retrieved_chunk_ids = [
        result["chunk_id"]
        for result in results
    ]

    print("=" * 80)
    print(f"Example: {index}")
    print(f"Question: {question}")
    print(f"Gold IDs: {gold_ids}")
    print(f"Retrieved IDs: {retrieved_chunk_ids}")

    for rank, result in enumerate(results, start=1):
        print("-" * 80)
        print(f"Rank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Score: {result['score']}")
        print(f"Title path: {result['metadata']['title_path']}")
        print(result["text"][:500])

def main() -> None:
    # Load the benchmark dataset containing evaluation questions and
    # their corresponding ground-truth chunk IDs.
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )
    
    # Initialize the retriever that will be evaluated.
    retriever = Retriever(
        embedding_service=EmbeddingService(),
        vector_store=VectorStore()
    )
    debug(dataset, retriever)
    # Initialize accumulators for Recall@k metrics.
    totals = {
        f"recall@{k}": 0
        for k in TOP_K_VALUES
    }

    # Accumulate reciprocal rank values to compute Mean Reciprocal Rank.
    mrr_total = 0.0

    # Retrieve enough results to evaluate the largest requested k.
    max_k = max(TOP_K_VALUES)

    for example in dataset:
        question = example["question"]
        gold_ids = example["gold_chunk_ids"]

        # Retrieve the top-k candidate chunks for the evaluation question.
        results = retriever.search(
            question=question,
            limit=max_k,
        )

        # Extract chunk IDs from the retrieved results.
        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]
        

        # Update Recall@k counters.
        for k in TOP_K_VALUES:
            totals[f"recall@{k}"] += hit_at_k(
                retrieved_ids=retrieved_ids,
                gold_ids=gold_ids,
                k=k,
            )

        # Accumulate reciprocal rank for MRR computation.
        mrr_total += reciprocal_rank(
            retrieved_ids=retrieved_ids,
            gold_ids=gold_ids,
        )

    count = len(dataset)

    # Convert metric counts into averages over the entire dataset.
    metrics = {
        key: value / count
        for key, value in totals.items()
    }

    metrics["mrr"] = mrr_total / count
    metrics["examples"] = count

    # Ensure the output directory exists before saving the results.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save the evaluation metrics for later comparison.
    OUTPUT_PATH.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    # Print the metrics for quick inspection.
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()