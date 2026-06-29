import json
from pathlib import Path

from app.build_chunks import build_chunks


def export_chunks(
    output_path: str = "experiments/results/chunks_with_ids.json",
    limit: int | None = None,
) -> None:
    """
    Exports generated chunks to a JSON file.

    This is useful for inspecting chunk quality and generating evaluation
    datasets for retriever benchmarking.
    """

    # Build chunks using the same pipeline as the ingestion process.
    chunks = build_chunks()

    output_file = Path(output_path)
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"Exported {len(chunks)} chunks to {output_file}"
    )


if __name__ == "__main__":
    export_chunks()