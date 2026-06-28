import json
from pathlib import Path
from tqdm import tqdm

from openai import OpenAI


INPUT_PATH = Path("experiments/results/chunks_preview.json")
OUTPUT_PATH = Path("experiments/results/evaluation_dataset.json")

MODEL = "qwen3:8b"

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


def build_prompt(chunk: dict) -> str:
    return f"""
You are creating an evaluation dataset for a Kubernetes RAG system.

Generate exactly 2 questions and short reference answers from the chunk below.

Rules:
- Each question must be answerable using only the chunk.
- Do not mention "the chunk", "the text", or "the document".
- Prefer concrete Kubernetes questions.
- Return valid JSON only.

Output format:
{{
  "items": [
    {{
      "question": "...",
      "answer": "..."
    }}
  ]
}}

Chunk:
{chunk["text"]}
""".strip()


def generate_items(chunk: dict) -> list[dict]:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": build_prompt(chunk),
            }
        ],
        temperature=0.2,
    )

    data = json.loads(response.choices[0].message.content)

    return [
        {
            "question": item["question"],
            "answer": item["answer"],
            "gold_chunk_ids": [chunk["chunk_id"]],
            "source_file": chunk["source_file"],
            "title_path": chunk["title_path"],
        }
        for item in data["items"]
    ]


def main() -> None:
    chunks = json.loads(INPUT_PATH.read_text(encoding="utf-8"))

    dataset = []

    for chunk in tqdm(chunks[:20], desc="Generating evaluation dataset"):
        if len(chunk["text"].split()) < 40:
            continue

        dataset.extend(generate_items(chunk))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Generated {len(dataset)} evaluation examples")


if __name__ == "__main__":
    main()