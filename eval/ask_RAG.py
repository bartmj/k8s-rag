import json
from pathlib import Path

import requests
import random

SAMPLE_SIZE = 30
SEED = 42

# ============================================================
# Configuration
# ============================================================

INPUT_PATH = Path(
    "eval/datasets/evaluation_dataset.json"
)

OUTPUT_PATH = Path(
    "eval/results/rag/results_baseline.json"
)

API_URL = "http://localhost:8000/ask"

LIMIT = 5
REQUEST_TIMEOUT = 600


# ============================================================
# JSON helpers
# ============================================================

def load_json(path: Path) -> list[dict]:
    """Load JSON dataset."""
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def save_json(
    data: list[dict],
    path: Path,
) -> None:
    """Save results to JSON."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# RAG API
# ============================================================

def ask_rag(
    question: str,
    limit: int,
) -> dict:
    response = requests.post(
        API_URL,
        json={
            "question": question,
            "limit": limit,
        },
        timeout=REQUEST_TIMEOUT,
    )

    if not response.ok:
        raise RuntimeError(
            f"RAG API returned {response.status_code}: "
            f"{response.text}"
        )

    return response.json()

# ============================================================
# Source normalization
# ============================================================

def validate_and_format_sources(
    sources: list[dict],
) -> list[dict]:
    """
    Convert RAG sources to the format required
    by the evaluation notebook.

    Expected format:

    [
        {
            "chunk_id": 123,
            "text": "..."
        }
    ]
    """

    normalized = []

    for source in sources:
        if "chunk_id" not in source:
            raise ValueError(
                "Source does not contain 'chunk_id'."
            )

        if "text" not in source:
            raise ValueError(
                "Source does not contain 'text'. "
                "Chunk text is required for evaluation."
            )

        normalized.append(
            {
                "chunk_id": source["chunk_id"],
                "text": source["text"],
            }
        )

    return normalized


# ============================================================
# Generate baseline results
# ============================================================

def generate_baseline_results(
    input_path: Path,
    output_path: Path,
    limit: int = 5,
) -> list[dict]:
    """
    Run evaluation questions through the RAG system.

    Existing results are loaded and preserved.
    Questions that have already been processed are skipped.
    """

    dataset = load_json(
        input_path
    )

    if len(dataset) < SAMPLE_SIZE:
        raise ValueError(
            f"Dataset contains only {len(dataset)} questions, "
            f"but SAMPLE_SIZE={SAMPLE_SIZE}."
        )

    rng = random.Random(SEED)

    dataset = rng.sample(
        dataset,
        SAMPLE_SIZE,
    )

    if output_path.exists():
        results = load_json(
            output_path
        )

        print(
            f"Loaded {len(results)} existing results."
        )
    else:
        results = []

    processed_questions = {
        result["question"]
        for result in results
    }

    total = len(dataset)

    for index, item in enumerate(
        dataset,
        start=1,
    ):
        question = item["question"]

        if question in processed_questions:
            print(
                f"[{index}/{total}] SKIPPED: "
                f"{question}"
            )
            continue

        reference_answer = item["answer"]
        gold_chunk_ids = item["gold_chunk_ids"]

        print(
            f"[{index}/{total}] "
            f"{question}"
        )

        try:
            rag_result = ask_rag(
                question=question,
                limit=limit,
            )

            rag_answer = rag_result["answer"]

            sources = validate_and_format_sources(
                rag_result.get(
                    "sources",
                    [],
                )
            )

            result = {
                "question": question,
                "answer": reference_answer,
                "gold_chunk_ids": gold_chunk_ids,
                "source_file": item.get("source_file"),
                "title_path": item.get("title_path"),
                "rag_response": {
                    "answer": rag_answer,
                    "sources": sources,
                },
                "manual_evaluation": {
                    "correctness": None,
                    "groundedness": None,
                    "answer_relevance": None,
                    "notes": "",
                },
            }

            results.append(
                result
            )

            processed_questions.add(
                question
            )

            save_json(
                results,
                output_path,
            )

        except Exception as error:
            print(
                f"ERROR for question {index}: "
                f"{error}"
            )

    print()
    print(
        f"Saved {len(results)}/{total} results "
        f"to {output_path}"
    )

    return results


def main() -> None:
    generate_baseline_results(
        input_path=INPUT_PATH,
        output_path=OUTPUT_PATH,
        limit=LIMIT,
    )


if __name__ == "__main__":
    main()