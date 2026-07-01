import json
from pathlib import Path
from tqdm import tqdm

from app.embeddings import EmbeddingService
from app.reranker import Reranker
from app.retriever import Retriever
from app.sparse_embeddings import SparseEmbeddingService
from app.vector_store import VectorStore


DATASET_PATH = Path("data/processed/evaluation_dataset.json")
OUTPUT_PATH = Path("experiments/results/retriever_evaluation.json")
CHUNKS_PATH = Path("data/processed/chunks_with_ids.json")

TOP_K_VALUES = [1, 3, 5]


def hit_at_k(
    retrieved_ids: list[int],
    gold_ids: set[int],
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
    gold_ids: set[int],
) -> float:
    """
    Returns the reciprocal rank of the first relevant retrieved chunk.

    If none of the retrieved chunks are relevant, returns 0.0.
    """

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in gold_ids:
            return 1.0 / rank

    return 0.0


def main() -> None:
    # Load the benchmark dataset containing evaluation questions and
    # their corresponding ground-truth chunk IDs.
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    # Load all chunks to include the expected (gold) chunk content
    # in failure reports.
    chunks = json.loads(
        CHUNKS_PATH.read_text(encoding="utf-8")
    )

    chunk_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }
    
    # Initialize the retriever that will be evaluated.
    retriever = Retriever(
        embedding_service=EmbeddingService(),
        sparse_embedding_service=SparseEmbeddingService(),
        vector_store=VectorStore(),
        reranker=Reranker(),
    )
    
    # Initialize accumulators for Recall@k metrics.
    totals = {
        f"recall@{k}": 0
        for k in TOP_K_VALUES
    }

    # Accumulate reciprocal rank values to compute Mean Reciprocal Rank.
    mrr_total = 0.0

    # Retrieve enough results to evaluate the largest requested k.
    max_k = max(TOP_K_VALUES)
    

    failures = []

    for example in tqdm(dataset, desc="Evaluating"):

        question = example["question"]
        gold_ids = set(example["gold_chunk_ids"])

        # Retrieve the top-k candidate chunks for the evaluation question.
        results_top_k = retriever.search(
            question=question,
            limit=max_k,
        )

        # Extract chunk IDs from the retrieved results.
        retrieved_ids = [
            result["chunk_id"]
            for result in results_top_k
        ]


        results_top_20 = retriever.search(
            question=question,
            limit=20,
        )
                
        if not gold_ids.intersection(retrieved_ids):
            failures.append({
                "question": question,
                "gold_chunk_ids": list(gold_ids),
                "gold_chunks": [
                    {
                        "chunk_id": chunk_id,
                        "title_path": chunk_by_id[chunk_id]["title_path"],
                        "source_file": chunk_by_id[chunk_id]["source_file"],
                        "text_preview": chunk_by_id[chunk_id]["text"][:500],
                    }
                    for chunk_id in gold_ids
                ],
                "gold_rank_in_top_20": next(
                    (
                        i + 1
                        for i, r in enumerate(results_top_20)
                        if r["chunk_id"] in gold_ids
                    ),
                    None,
                ),
                    "returned_chunk_ids": retrieved_ids,
                "results": [
                    {
                        "rank": i + 1,
                        "chunk_id": r["chunk_id"],
                        "score": r["score"],
                        "title_path": r["metadata"].get("title_path"),
                        "source_file": r["metadata"].get("source_file"),
                        "text_preview": r["text"][:500],
                    }
                    for i, r in enumerate(results_top_k)
                ],
            })
        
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

    output = {
        "metrics": metrics,
        "failures": failures,
    }

    # Save the evaluation metrics for later comparison.
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Print the output for quick inspection.
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()