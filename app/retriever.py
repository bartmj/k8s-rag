from app.embeddings import EmbeddingService
from app.vector_store import VectorStore


class Retriever:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search(
        self,
        question: str,
        limit: int = 5,
    ) -> list[dict]:
        query_vector = self.embedding_service.embed_query(question)

        points = self.vector_store.search(
            query_vector=query_vector,
            limit=limit,
        )


        return [
            {
                "chunk_id": point.payload.get("chunk_id"),
                "score": point.score,
                "text": point.payload.get("text", ""),
                "metadata": {
                    "source_file": point.payload.get("source_file"),
                    "title": point.payload.get("title"),
                    "title_path": point.payload.get("title_path"),
                    "url": point.payload.get("url"),
                },
            }
            for point in points
        ]