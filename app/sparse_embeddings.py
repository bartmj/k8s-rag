from fastembed import SparseTextEmbedding
from qdrant_client import models


class SparseEmbeddingService:
    """Generates sparse BM25 embeddings for Qdrant."""

    def __init__(
        self,
        model_name: str = "Qdrant/bm25",
    ) -> None:
        """Load the sparse embedding model."""

        self.model = SparseTextEmbedding(model_name=model_name)

    def embed(
        self,
        texts: list[str],
    ) -> list[models.SparseVector]:
        """Generate sparse embeddings for multiple texts."""

        embeddings = self.model.embed(texts)

        return [
            models.SparseVector(
                indices=embedding.indices.tolist(),
                values=embedding.values.tolist(),
            )
            for embedding in embeddings
        ]

    def embed_query(
        self,
        text: str,
    ) -> models.SparseVector:
        """Generate a sparse embedding for a single query."""

        return self.embed([text])[0]