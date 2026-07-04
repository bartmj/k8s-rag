import argparse
import json
from pathlib import Path

import requests
from tqdm import tqdm

default=Path("eval/datasets/questions.json")
default=Path("eval/results/results_baseline.json")

def load_questions(path: Path) -> list[dict]:
    """Load evaluation questions from a JSON file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_results(path: Path, results: list[dict]) -> None:
    """Save evaluation results to a JSON file."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )


def ask_api(base_url: str, question: str, limit: int) -> dict:
    """Call the /ask endpoint for a single question."""
    response = requests.post(
        f"{base_url}/ask",
        json={
            "question": question,
            "limit": limit,
        },
        timeout=1200,
    )

    response.raise_for_status()
    return response.json()


def run_eval(
    questions_path: Path,
    results_path: Path,
    base_url: str,
) -> None:
    """Run evaluation questions against the RAG API."""
    questions = load_questions(questions_path)
    results = []

    for item in tqdm(
        questions,
        desc="Evaluating",
        unit="question",
    ):
        question = item["question"]
        limit = item.get("limit", 5)

        api_response = ask_api(
            base_url=base_url,
            question=question,
            limit=limit,
        )

        results.append(
            {
                "question": question,
                "limit": limit,
                "rag_response": api_response,
                "evaluation": {
                    "retrieval_score": None,
                    "correctness": None,
                    "completeness": None,
                    "groundedness": None,
                    "clarity": None,
                    "hallucination": None,
                    "error_type": None,
                    "notes": "",
                },
            }
        )

    save_results(results_path, results)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("eval/datasets/questions.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/results_baseline.json"),
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run_eval(
        questions_path=args.questions,
        results_path=args.output,
        base_url=args.base_url,
    )