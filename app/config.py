from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Paths
    kubernetes_website_dir: Path = Path("data/kubernetes-website")
    raw_docs_dir: Path = Path("data/kubernetes-website/content/en/docs")
    code_samples_dir: Path = Path(
        "data/kubernetes-website/content/en/examples"
    )
    includes_dir: Path = Path("data/kubernetes-website/content/en/includes")
    chunks_dir: Path = Path("data/processed/chunks.json")

    # Qdrant
    qdrant_url: str
    qdrant_api_key: str | None = None
    qdrant_collection: str = "k8s_docs_baseline_v0"

    # Kubernetes
    k8s_docs_prefix: str = "content/en/docs/"
    kubernetes_base_url: str = "https://kubernetes.io"

    # Hugo serwer 
    docs_server_url: str = "http://localhost:1313"
    content_dir: Path = kubernetes_website_dir / "content/en"

    # Embeddings
    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # LLM (Ollama)
    llm_base_url: str = "http://host.docker.internal:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen3:8b"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    debug_short_chunks: bool = False  # Set to True to print short chunks for debugging

settings = Settings()