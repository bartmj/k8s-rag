from app.embeddings import EmbeddingModel
from app.vector_store import VectorStore


class Retriever:
    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.store = VectorStore()

    def search(self, query: str, limit: int = 5) -> list[dict]:
        vector = self.embedding_model.embed([query])[0]

        results = self.store.client.query_points(
            collection_name=self.store.collection,
            query=vector,
            limit=limit,
        ).points

        return [
            {
                "score": point.score,
                "text": point.payload["text"],
                "source_path": point.payload.get("source_path"),
                "metadata": point.payload,
            }
            for point in results
        ]