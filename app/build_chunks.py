import json
from pathlib import Path

from app.chunker import chunk_markdown
from app.config import settings
from app.loaders import load_markdown_files


OUTPUT_PATH = Path("data/processed/chunks.json")


def is_low_value_chunk(chunk: dict) -> bool:
    """Return True for small index chunks that are not useful for retrieval."""
    return (
        chunk["source_file"].endswith("_index.md")
        and chunk["word_count"] < 50
        and not chunk["links"]
    )


def build_chunks() -> list[dict]:
    """Load Markdown files, split them into chunks, and assign chunk IDs."""
    # Load all Markdown documents from the configured documentation directory.
    docs = sorted(
        load_markdown_files(str(settings.raw_docs_dir)),
        key=lambda doc: doc["path"],
    )

    all_chunks = []

    for doc in docs:
        # Split the document into semantic chunks.
        chunks = chunk_markdown(
            markdown=doc["text"],
            source_file=doc["path"],
        )

        # Remove chunks that are unlikely to improve retrieval quality.
        chunks = [
            chunk
            for chunk in chunks
            if not is_low_value_chunk(chunk)
        ]

        all_chunks.extend(chunks)

    # Assign stable sequential IDs to all chunks.
    for chunk_id, chunk in enumerate(all_chunks):
        chunk["chunk_id"] = chunk_id

    return all_chunks


def main() -> None:
    """Build and save the processed chunk dataset."""
    # Generate chunks using the shared chunking pipeline.
    chunks = build_chunks()

    # Ensure the output directory exists.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save the chunk dataset as formatted JSON.
    OUTPUT_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved {len(chunks)} chunks to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()