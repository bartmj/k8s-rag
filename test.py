from app.loaders import load_markdown_files
from app.cleaner import clean_markdown


def main() -> None:
    docs = load_markdown_files("data/raw")

    if not docs:
        raise RuntimeError("No documents found in data/raw")

    cleaned = clean_markdown(docs[0]["text"])

    print(f"Loaded docs: {len(docs)}")
    print(f"Source: {docs[0]['path']}")
    print("-" * 80)
    print(cleaned[:1000])