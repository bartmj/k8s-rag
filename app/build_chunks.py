import json

from app.chunker import chunk_markdown
from app.config import settings
from app.loaders import load_kubernetes_version, load_markdown_files


INTRO_PHRASES = (
    "This page provides",
    # "This page explains",
    # "This page describes",
    # "This section describes",
    # "This page shows",
    # "Learn about",
)


def should_discard_intro_chunk(chunk: dict) -> bool:
    """Return True if the chunk is an uninformative introductory paragraph."""
    if chunk["chunk_index"] != 0:
        return False

    if chunk["word_count"] >= 40:
        return False

    text = chunk["text"].strip()

    # Keep chunks that already contain richer Markdown structure.
    if any(token in text for token in ("#", "* ", "- ", "```")):
        return False

    return text.startswith(INTRO_PHRASES)


def build_chunks() -> list[dict]:
    """Load Markdown files, split them into chunks, and assign chunk IDs."""
    kubernetes_version = load_kubernetes_version(
        str(settings.kubernetes_website_dir)
    )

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
            kubernetes_version=kubernetes_version,

        )

        # Remove chunks that are unlikely to improve retrieval quality.
        chunks = [
            chunk
            for chunk in chunks
            if not should_discard_intro_chunk(chunk)
        ]

        all_chunks.extend(chunks)

    # Assign stable sequential IDs to all chunks.
    for chunk_id, chunk in enumerate(all_chunks):
        chunk["chunk_id"] = chunk_id

    return all_chunks


def save_chunks(chunks: list[dict]) -> None:
    """Save processed chunks to the configured JSON file."""
    # Ensure the output directory exists.
    settings.chunks_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the chunk dataset as formatted JSON.
    settings.chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    """Build and save the processed chunk dataset."""
    chunks = build_chunks()
    save_chunks(chunks)

    print(f"Saved {len(chunks)} chunks to {settings.chunks_path}")


if __name__ == "__main__":
    main()