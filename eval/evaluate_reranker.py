from __future__ import annotations


import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from qdrant_client.models import ScoredPoint

from app.reranker import Reranker
from app.embeddings import EmbeddingService
from app.retriever import Retriever
from app.sparse_embeddings import (
    SparseEmbeddingService,
)
from app.vector_store import VectorStore
from app.reranker import RerankedCandidate

DEFAULT_RETRIEVAL_LIMIT = 10
DEFAULT_DATASET_PATH = Path(
    "eval/datasets/evaluation_dataset.json"
)
DEFAULT_OUTPUT_PATH = Path(
    "eval/results/reranker/reranker_evaluation.json"
)


def load_evaluation_dataset(
    dataset_path: Path,
) -> list[dict[str, Any]]:
    """Load the evaluation dataset from a JSON file."""

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset does not exist: "
            f"{dataset_path}"
        )

    with dataset_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if isinstance(data, dict):
        if "items" in data:
            data = data["items"]
        else:
            raise ValueError(
                "Dataset must be a list or contain "
                "an 'items' list."
            )

    if not isinstance(data, list):
        raise ValueError(
            "Evaluation dataset must contain a list."
        )

    return data


def extract_gold_ids(
    item: dict[str, Any],
) -> set[str]:
    """
    Extract relevant chunk IDs from an evaluation item.

    Supported fields:
    - gold_chunk_id
    - chunk_id
    - gold_ids
    - gold_chunk_ids
    """

    if "gold_ids" in item:
        raw_gold_ids = item["gold_ids"]
    elif "gold_chunk_ids" in item:
        raw_gold_ids = item["gold_chunk_ids"]
    elif "gold_chunk_id" in item:
        raw_gold_ids = [item["gold_chunk_id"]]
    elif "chunk_id" in item:
        raw_gold_ids = [item["chunk_id"]]
    else:
        raise ValueError(
            "Evaluation item does not contain a gold "
            "chunk ID."
        )

    if not isinstance(raw_gold_ids, list):
        raw_gold_ids = [raw_gold_ids]

    gold_ids = {
        str(gold_id)
        for gold_id in raw_gold_ids
        if gold_id is not None
    }

    if not gold_ids:
        raise ValueError(
            "Evaluation item contains no valid gold IDs."
        )

    return gold_ids


def get_result_chunk_id(
    result: ScoredPoint | RerankedCandidate,
) -> str | None:
    """Return the chunk ID from a retrieved or reranked candidate."""

    if isinstance(result, RerankedCandidate):
        point = result.candidate
    else:
        point = result

    payload = point.payload or {}
    chunk_id = payload.get("chunk_id")

    if chunk_id is None:
        return None

    return str(chunk_id)


def find_gold_rank(
    results: list[ScoredPoint]
    | list[RerankedCandidate],
    gold_ids: set[str],
) -> int | None:
    """Return the 1-based rank of the first relevant chunk."""

    return next(
        (
            rank
            for rank, result in enumerate(
                results,
                start=1,
            )
            if get_result_chunk_id(result) in gold_ids
        ),
        None,
    )


def reciprocal_rank(
    rank: int | None,
) -> float:
    """Return the reciprocal rank."""

    if rank is None:
        return 0.0

    return 1.0 / rank


def compute_metrics(
    ranks: list[int | None],
    recall_values: tuple[int, ...] = (
        1,
        3,
        5,
        10,
    ),
) -> dict[str, float | int]:
    """Compute Recall@k and MRR from gold ranks."""

    if not ranks:
        return {
            "examples": 0,
            "mrr": 0.0,
        }

    examples = len(ranks)

    metrics: dict[str, float | int] = {
        "examples": examples,
    }

    for k in recall_values:
        hits = sum(
            rank is not None and rank <= k
            for rank in ranks
        )

        metrics[f"recall@{k}"] = hits / examples

    metrics["mrr"] = sum(
        reciprocal_rank(rank)
        for rank in ranks
    ) / examples

    return metrics


def determine_change(
    rank_before: int | None,
    rank_after: int | None,
) -> str:
    """Classify the effect of reranking."""

    if rank_before is None and rank_after is None:
        return "not_retrieved"

    if rank_before is None:
        # Reranking cannot normally add a missing candidate,
        # but this handles unusual implementations.
        return "improved"

    if rank_after is None:
        return "degraded"

    if rank_after < rank_before:
        return "improved"

    if rank_after > rank_before:
        return "degraded"

    return "unchanged"


def calculate_metric_deltas(
    metrics_before: dict[str, float | int],
    metrics_after: dict[str, float | int],
) -> dict[str, float]:
    """Calculate metric differences after reranking."""

    deltas: dict[str, float] = {}

    for metric_name in (
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "mrr",
    ):
        before = float(
            metrics_before.get(
                metric_name,
                0.0,
            )
        )
        after = float(
            metrics_after.get(
                metric_name,
                0.0,
            )
        )

        deltas[metric_name] = after - before

    return deltas


def evaluate_reranker(
    retriever: Retriever,
    reranker: Reranker,
    evaluation_items: list[dict[str, Any]],
    retrieval_limit: int = DEFAULT_RETRIEVAL_LIMIT,
) -> dict[str, Any]:
    """
    Evaluate retrieval results before and after reranking.

    For each question:
    - retrieve a larger candidate pool,
    - evaluate the original top-k ranking,
    - rerank the same candidate pool,
    - evaluate the reranked top-k ranking.
    """

    evaluation_rows: list[dict[str, Any]] = []
    ranks_before: list[int | None] = []
    ranks_after: list[int | None] = []

    total_retrieval_time = 0.0
    total_reranking_time = 0.0

    final_limit = retrieval_limit
    candidate_limit = max(
        final_limit * 5,
        20,
    )

    for example_index, item in enumerate(
        evaluation_items,
        start=1,
    ):
        question = item.get("question")

        if not isinstance(question, str):
            raise ValueError(
                f"Example {example_index} has no valid "
                "'question' field."
            )

        question = question.strip()

        if not question:
            raise ValueError(
                f"Example {example_index} contains an "
                "empty question."
            )

        gold_ids = extract_gold_ids(item)

        retrieval_started = perf_counter()

        candidates = retriever.retrieve_candidates(
            question=question,
            limit=candidate_limit,
        )

        retrieval_time = (
            perf_counter()
            - retrieval_started
        )
        total_retrieval_time += retrieval_time

        results_before = candidates[
            :final_limit
        ]

        rank_before = find_gold_rank(
            results_before,
            gold_ids,
        )

        reranking_started = perf_counter()

        reranked_candidates = reranker.rerank(
            question=question,
            candidates=candidates,
        )

        reranking_time = (
            perf_counter()
            - reranking_started
        )
        total_reranking_time += reranking_time

        top_reranked_candidates = reranked_candidates[
            :final_limit
        ]

        results_after = [
            result.candidate
            for result in top_reranked_candidates
        ]

        rank_after = find_gold_rank(
            results_after,
            gold_ids,
        )

        change = determine_change(
            rank_before,
            rank_after,
        )

        ranks_before.append(
            rank_before
        )
        ranks_after.append(
            rank_after
        )

        evaluation_rows.append(
            {
                "example_index": example_index,
                "question": question,
                "gold_ids": sorted(gold_ids),
                "rank_before": rank_before,
                "rank_after": rank_after,
                "rank_change": (
                    rank_before - rank_after
                    if (
                        rank_before is not None
                        and rank_after is not None
                    )
                    else None
                ),
                "change": change,
                "reciprocal_rank_before": (
                    reciprocal_rank(
                        rank_before
                    )
                ),
                "reciprocal_rank_after": (
                    reciprocal_rank(
                        rank_after
                    )
                ),
                "retrieval_time_seconds": (
                    retrieval_time
                ),
                "reranking_time_seconds": (
                    reranking_time
                ),
                "ranking_before": [
                    get_result_chunk_id(
                        candidate
                    )
                    for candidate in results_before
                ],
                "ranking_after": [
                    get_result_chunk_id(
                        candidate
                    )
                    for candidate in results_after
                ],
                "candidate_pool": [
                    get_result_chunk_id(
                        candidate
                    )
                    for candidate in candidates
                ],
            }
        )

        print(
            f"[{example_index}/"
            f"{len(evaluation_items)}] "
            f"before={rank_before}, "
            f"after={rank_after}, "
            f"change={change}"
        )

    metrics_before = compute_metrics(
        ranks_before
    )
    metrics_after = compute_metrics(
        ranks_after
    )

    metric_deltas = calculate_metric_deltas(
        metrics_before,
        metrics_after,
    )

    improved = sum(
        row["change"] == "improved"
        for row in evaluation_rows
    )
    unchanged = sum(
        row["change"] == "unchanged"
        for row in evaluation_rows
    )
    degraded = sum(
        row["change"] == "degraded"
        for row in evaluation_rows
    )
    not_retrieved = sum(
        row["change"] == "not_retrieved"
        for row in evaluation_rows
    )

    examples = len(
        evaluation_rows
    )

    return {
        "configuration": {
            "final_limit": final_limit,
            "candidate_limit": candidate_limit,
            "examples": examples,
        },
        "before_reranking": (
            metrics_before
        ),
        "after_reranking": (
            metrics_after
        ),
        "delta": metric_deltas,
        "rank_changes": {
            "improved": improved,
            "unchanged": unchanged,
            "degraded": degraded,
            "not_retrieved": (
                not_retrieved
            ),
            "improved_percentage": (
                improved / examples
                if examples
                else 0.0
            ),
            "degraded_percentage": (
                degraded / examples
                if examples
                else 0.0
            ),
        },
        "timing": {
            "total_retrieval_seconds": (
                total_retrieval_time
            ),
            "total_reranking_seconds": (
                total_reranking_time
            ),
            "average_retrieval_seconds": (
                total_retrieval_time
                / examples
                if examples
                else 0.0
            ),
            "average_reranking_seconds": (
                total_reranking_time
                / examples
                if examples
                else 0.0
            ),
        },
        "examples": evaluation_rows,
    }


def format_percentage(
    value: float,
) -> str:
    """Format a metric as a percentage."""

    return f"{value * 100:.2f}%"


def format_delta(
    value: float,
) -> str:
    """Format a signed metric difference."""

    return f"{value * 100:+.2f} pp"


def print_summary(
    results: dict[str, Any],
) -> None:
    """Print an unambiguous reranker comparison."""

    before = results["before_reranking"]
    after = results["after_reranking"]
    delta = results["delta"]
    changes = results["rank_changes"]
    timing = results["timing"]

    print()
    print("=" * 72)
    print("RERANKER EVALUATION")
    print("=" * 72)

    print(
        f"{'Metric':<15}"
        f"{'Before':>15}"
        f"{'After':>15}"
        f"{'Difference':>18}"
    )
    print("-" * 72)

    for metric_name in (
        "recall@1",
        "recall@3",
        "recall@5",
        "recall@10",
        "mrr",
    ):
        print(
            f"{metric_name:<15}"
            f"{format_percentage(float(before[metric_name])):>15}"
            f"{format_percentage(float(after[metric_name])):>15}"
            f"{format_delta(float(delta[metric_name])):>18}"
        )

    print("-" * 72)
    print(
        f"Improved examples:  "
        f"{changes['improved']}"
    )
    print(
        f"Unchanged examples: "
        f"{changes['unchanged']}"
    )
    print(
        f"Degraded examples:  "
        f"{changes['degraded']}"
    )
    print(
        f"Not retrieved:      "
        f"{changes['not_retrieved']}"
    )

    print()
    print(
        "Average retrieval time: "
        f"{timing['average_retrieval_seconds']:.4f} s"
    )
    print(
        "Average reranking time: "
        f"{timing['average_reranking_seconds']:.4f} s"
    )

    mrr_delta = float(delta["mrr"])
    recall_at_1_delta = float(
        delta["recall@1"]
    )

    print()
    print("=" * 72)

    if (
        mrr_delta > 0
        and recall_at_1_delta >= 0
    ):
        print(
            "CONCLUSION: The reranker improves "
            "the ranking."
        )
    elif (
        mrr_delta < 0
        and recall_at_1_delta <= 0
    ):
        print(
            "CONCLUSION: The reranker degrades "
            "the ranking."
        )
    else:
        print(
            "CONCLUSION: The result is mixed. "
            "Review individual metrics and examples."
        )

    print(
        f"MRR difference: "
        f"{format_delta(mrr_delta)}"
    )
    print(
        f"Recall@1 difference: "
        f"{format_delta(recall_at_1_delta)}"
    )
    print("=" * 72)


def save_results(
    results: dict[str, Any],
    output_path: Path,
) -> None:
    """Save detailed evaluation results as JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )


def build_retriever() -> Retriever:
    embedding_service = EmbeddingService()
    sparse_embedding_service = (
        SparseEmbeddingService()
    )
    vector_store = VectorStore()

    return Retriever(
        embedding_service=embedding_service,
        sparse_embedding_service=(
            sparse_embedding_service
        ),
        vector_store=vector_store,
        reranker=None,
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare retrieval metrics before and "
            "after cross-encoder reranking."
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the evaluation JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for detailed evaluation results.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_RETRIEVAL_LIMIT,
        help=(
            "Number of candidates retrieved and "
            "passed to the reranker."
        ),
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default=(
            "cross-encoder/"
            "ms-marco-MiniLM-L6-v2"
        ),
        help="Cross-encoder model name.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the reranker evaluation."""

    args = parse_arguments()

    if args.limit <= 0:
        raise ValueError(
            "Retrieval limit must be greater than zero."
        )

    evaluation_items = load_evaluation_dataset(
        args.dataset
    )

    retriever = build_retriever()

    reranker = Reranker(
        model_name=args.reranker_model,
    )

    results = evaluate_reranker(
        retriever=retriever,
        reranker=reranker,
        evaluation_items=evaluation_items,
        retrieval_limit=args.limit,
    )

    print_summary(results)

    save_results(
        results,
        args.output,
    )

    print()
    print(
        f"Detailed results saved to: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()