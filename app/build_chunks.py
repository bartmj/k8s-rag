import json
from pathlib import Path
from urllib.parse import quote

from app.config import settings
from app.html_chunker import build_chunks_from_page
from app.loaders import load_markdown_files


INCLUDED_PATHS = {
    "docs/concepts/overview",
    "docs/concepts/architecture",
    "docs/concepts/workloads/pods",
    "docs/concepts/workloads/controllers/deployment",
    "docs/concepts/services-networking/service",
    "docs/concepts/configuration/configmap",
    "docs/concepts/configuration/secret",
    "docs/concepts/configuration/manage-resources-containers",
    "docs/concepts/overview/working-with-objects/namespaces",
}


def normalize_source_path(path: str) -> str:
    """Return a normalized POSIX source path."""
    return Path(path).as_posix()


def should_skip_document(doc: dict) -> bool:
    """Return whether a document should be excluded from chunking."""
    path = Path(doc["path"]).as_posix()

    return not any(
        included_path in path
        for included_path in INCLUDED_PATHS
    )


def source_file_to_url(source_file: str) -> str:
    """Convert a Kubernetes source file path to a documentation URL."""
    relative_path = (
        Path(source_file)
        .relative_to(settings.content_dir)
        .with_suffix("")
    )

    if relative_path.name in {"_index", "index"}:
        relative_path = relative_path.parent

    url_path = relative_path.as_posix().strip("/")

    return (
        f"{settings.docs_server_url}/"
        f"{url_path}/"
    )


def build_chunks() -> list[dict]:
    """Load documentation paths and build chunks from rendered HTML pages."""
    docs = sorted(
        load_markdown_files(
            str(settings.raw_docs_dir)
        ),
        key=lambda doc: doc["path"],
    )

    all_chunks: list[dict] = []

    for doc in docs:
        if should_skip_document(doc):
            print(
                f"Skipping excluded document: "
                f"{doc['path']}"
            )
            continue

        source_file = normalize_source_path(
            doc["path"]
        )

        url = source_file_to_url(
            source_file
        )

        print(
            f"Chunking: {url}"
        )

        try:
            chunks = build_chunks_from_page(
                url=url,
                source_file=source_file,
            )
        except Exception as error:
            print(
                f"Could not process {url}: {error}"
            )
            continue

        all_chunks.extend(chunks)

    for chunk_id, chunk in enumerate(
        all_chunks,
        start=1,
    ):
        chunk["chunk_id"] = chunk_id

    return all_chunks


def save_chunks(
    chunks: list[dict],
) -> None:
    """Save processed chunks to the configured JSON file."""
    settings.chunks_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings.chunks_dir.write_text(
        json.dumps(
            chunks,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    """Build and save the processed chunk dataset."""
    chunks = build_chunks()

    save_chunks(
        chunks
    )

    print(
        f"Saved {len(chunks)} chunks "
        f"to {settings.chunks_dir}"
    )


if __name__ == "__main__":
    main()