import csv
import re
from pathlib import Path


K8S_DOCS_PREFIX = "content/en/docs/"


def clean_text(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_source_file(chunk: dict) -> str:
    return (
        chunk.get("source_file")
        or chunk.get("source")
        or chunk.get("path")
        or ""
    )


def get_url(source_file: str) -> str:
    if not source_file:
        return ""

    normalized_path = source_file.replace("\\", "/")

    if K8S_DOCS_PREFIX in normalized_path:
        normalized_path = normalized_path.split(K8S_DOCS_PREFIX, 1)[1]

    normalized_path = normalized_path.replace("_index.md", "")
    normalized_path = normalized_path.replace("index.md", "")
    normalized_path = normalized_path.replace(".md", "/")

    return f"https://kubernetes.io/docs/{normalized_path}"


def get_slug(source_file: str) -> str:
    path = Path(source_file)

    slug = path.stem
    slug = slug.replace("_index", "index")
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", slug)
    slug = slug.strip("_").lower()

    return slug or "chunk"


def save_k8s_dataset(
    chunks: list[dict],
    output_path: str,
) -> None:
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "id",
        "chunk_id",
        "text",
        "source_file",
        "title",
        "section",
        "url",
        "word_count",
        "char_count",
    ]

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for index, chunk in enumerate(chunks):
            raw_text = chunk.get("text", "")
            text = clean_text(raw_text)

            source_file = get_source_file(chunk)
            slug = get_slug(source_file)

            writer.writerow(
                {
                    "id": index,
                    "chunk_id": f"{slug}_{index:04d}",
                    "text": text,
                    "source_file": source_file,
                    "title": chunk.get("title", ""),
                    "section": chunk.get("section", ""),
                    "url": chunk.get("url") or get_url(source_file),
                    "word_count": len(text.split()),
                    "char_count": len(text),
                }
            )