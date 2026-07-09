from pathlib import Path
import tomllib
from typing import TypedDict


class RawDocument(TypedDict):
    path: str
    text: str


# ładuje pliki markdown i zwraca listę dokumentów
def load_markdown_files(directory: str) -> list[RawDocument]:
    # tworzy obiekt reprezentujący ścieżkę systemową
    base_path = Path(directory)

    if not base_path.exists():
        raise FileNotFoundError(
            f"Directory does not exist: {directory}"
        )

    if not base_path.is_dir():
        raise NotADirectoryError(
            f"Path is not a directory: {directory}"
        )

    # lista załadowanych dokumentów
    documents: list[RawDocument] = []

    # zapisuje każdy plik markdown jako RawDocument
    for path in sorted(base_path.rglob("*.md")):
        if path.is_file():
            documents.append(
                {
                    "path": str(path),
                    "text": path.read_text(
                        encoding="utf-8"
                    ),
                }
            )

    return documents


def load_kubernetes_version(repo_root: str) -> str:
    """Load the Kubernetes documentation version from hugo.toml."""
    config_path = Path(repo_root) / "hugo.toml"

    with config_path.open("rb") as f:
        config = tomllib.load(f)

    return config["params"]["version"].removeprefix("v")

    
def load_kubernetes_docs(repo_root: str) -> tuple[list[RawDocument], str]:
    version = load_kubernetes_version(repo_root)
    documents = load_markdown_files(
        Path(repo_root) / "content" / "en"
    )
    return documents, version