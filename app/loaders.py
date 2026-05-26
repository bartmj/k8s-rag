from pathlib import Path
from typing import TypedDict


class RawDocument(TypedDict):
    path: str
    text: str


# funkcja przyjmuje string (directory) i zwraca listę słowników o strukturze RawDocument
def load_markdown_files(directory: str) -> list[RawDocument]:
    # tworzy obiekt Path, który reprezentuje ścieżkę systemową
    base_path = Path(directory)
    print("base",base_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    
    if not base_path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {directory}")
    # tworzy pustą listę zawierającą elementy typu RawDocument
    documents: list[RawDocument] = []
    # każdy plik pod daną ścieżką zapisuje jako obiekt RawDocument
    for path in sorted(base_path.rglob("*.md")):
        if path.is_file():
            documents.append({
                "path": str(path),
                "text": path.read_text(encoding="utf-8"),
            })

    return documents

# docs = load_markdown_files("/home/bart/Projects/k8s-rag/data/raw/")
