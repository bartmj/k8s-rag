import json

from app.chunker import chunk_markdown
from app.config import settings
from app.loaders import load_kubernetes_version, load_markdown_files


def build_chunks() -> list[dict]:
    """Load Markdown files, split them into chunks, and assign chunk IDs."""
    kubernetes_version = load_kubernetes_version(
        str(settings.kubernetes_website_dir)
    )

    docs = sorted(
        load_markdown_files(str(settings.raw_docs_dir)),
        key=lambda doc: doc["path"],
    )

    all_chunks = []

    for doc in docs:
        chunks = chunk_markdown(
            markdown=doc["text"],
            source_file=doc["path"],
            kubernetes_version=kubernetes_version,
        )

        all_chunks.extend(chunks)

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