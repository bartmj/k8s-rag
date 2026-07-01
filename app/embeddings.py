from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Generates dense embeddings using a SentenceTransformer model."""

    def __init__(
        self,
        model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
    ) -> None:
        """Load the embedding model."""

        self.model = SentenceTransformer(model_name)

    def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate normalized embeddings for multiple texts."""

        return self.model.encode(
            texts,
            normalize_embeddings=True,
        ).tolist()

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """Generate a normalized embedding for a single query."""

        return self.embed([text])[0]