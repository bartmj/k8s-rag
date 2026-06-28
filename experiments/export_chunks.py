import json
from pathlib import Path

from app.chunker import chunk_markdown
from app.loaders import load_markdown_files

RAW_DOCS_DIR = "data/kubernetes-website/content/en/docs"

def export_chunks_to_json(
    output_path: str = "experiments/results/chunks_preview.json",
    limit: int | None = None,
) -> None:
    """
    Exports generated chunks to a JSON file for manual inspection.

    This is useful for checking whether Markdown sections, code samples,
    links, and metadata are processed correctly before uploading data
    to Qdrant.
    """

    docs = sorted(
    load_markdown_files(RAW_DOCS_DIR),
        key=lambda doc: doc["path"],
    )
    exported_chunks = []

    for doc in docs:
        chunks = chunk_markdown(
            markdown=doc["text"],
            source_file=doc["path"],
        )

        for chunk in chunks:
            exported_chunks.append(chunk)

            if limit is not None and len(exported_chunks) >= limit:
                break

        if limit is not None and len(exported_chunks) >= limit:
            break

    for chunk_id, chunk in enumerate(exported_chunks):
        chunk["chunk_id"] = chunk_id

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            exported_chunks,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Exported {len(exported_chunks)} chunks to {output_file}")


def export_chunks_for_file(
    source_file: str,
    output_path: str = "experiments/results/chunks_single_file.json",
) -> None:
    """
    Exports chunks for one Markdown file.

    This is the best option when debugging a specific document, for
    example ConfigMap or Deployment docs.
    """

    source_path = Path(source_file)

    markdown = source_path.read_text(encoding="utf-8")

    chunks = chunk_markdown(
        markdown=markdown,
        source_file=str(source_path),
    )

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Exported {len(chunks)} chunks to {output_file}")


if __name__ == "__main__":
    export_chunks_to_json()